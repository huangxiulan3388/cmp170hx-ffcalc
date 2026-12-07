#!/usr/bin/env python3
"""Execute a verified ffcalc burn plan on a live CMP 170HX.

    python3 -m ffcalc.burntool status --bdf 0000:05:00.0
    python3 -m ffcalc.burntool burn  plans/<uuid>.burn.json \
        --dump cards/<uuid>.json --bdf 0000:05:00.0 [--rows 315] [--yes]

burn refuses to touch the card unless:
  1. the plan does not report a gap in itself: `gen` writes `incomplete` into the
     file for any field family the snapshot could not be asked about, and the
     offline checks below cannot see records that were never generated
     (--allow-incomplete says the gap is intended);
  2. simulate() on the plan against the card dump is error-free (row
     occupancy, old values, re-encode, FF range all check out);
  3. every column write in the plan is on the allowlist, single-bit, and chains
     onto what this card's snapshot says its factory rows hold -- checked before
     the prompt, so a hand-edited plan is refused while the card is untouched;
  4. the fuse controller sits in the write window (idle, FUSEDEBUG=0,
     CRC=0x55, EFP=1, DSOV=0) -- checked again after CMD_SENSE;
  5. every target row still reads what the snapshot says (FF rows: blank, or
     exactly this plan's record; column rows: exactly the value this plan was
     derived from, or a value further along the same plan's own chain) -- or
     already holds exactly its planned record (interrupted run: that row is
     skipped, re-running the same plan is safe).
Before the first write the plan's own warnings are echoed, and the YES prompt comes
after them and after the offline checks: a plan carrying the fused device id rewrite
(`ffcalc gen --a100`) says it here, at the moment of no return. A plan carrying
column writes (`ffcalc gen --column`) says so too and gets the order it needs: FF
records first, the one-bit column writes second, the device-id rows last, so a run
stopped by an irreversible write leaves a card that still answers to its old id with
the host-side overrides intact.
Each record is programmed one at a time and read back; a poisoned
controller (FUSECTRL=0xBADFxxxx) aborts the whole run and you must
cold-boot before any further access. See docs/BURNING.md.
"""
import argparse
import functools
import sys

from . import columnfuses, ffmacro
from .capture import open_bar0, rd as _rd, wr as _wr
from .dump import BadSnapshot, load_dump, load_plan, row_index
from .optionmap import DEVID_KEYS
from .simulate import simulate

#: Fields whose records move the card's identity, and which therefore go last
#: when a plan also carries column writes (see cmd_burn's ordering note).
_ID_FIELDS = set(DEVID_KEYS)


def wanted_rows(text):
    """`--rows 315,010` -> {315, 10}, read with the grammar a snapshot's row
    keys use (see ffcalc/dump.py) rather than ``int(text, 0)``. The row number
    typed here is one the operator just read out of the snapshot, and that file
    writes it as ``"010"``; base 0 refuses a leading zero, and a traceback in
    front of somebody holding a live card is not an answer.
    """
    return {row_index(part, "--rows") for part in text.split(",")}


def _load_pair(plan_path, dump_path, log):
    """(plan, dump) or None after a REFUSED line.

    Both files are load-bearing: the snapshot is what every row is re-read
    against before an irreversible burn, so an unreadable or truncated one
    means "do not touch the card" -- said out loud, not as a Python
    traceback in front of somebody holding a live card. BadPlan is a
    BadSnapshot, so one handler covers both files.
    """
    try:
        plan = load_plan(plan_path)
        dump = load_dump(dump_path)
    except BadSnapshot as e:
        log("REFUSED: %s" % e)
        return None
    return plan, dump


def _column_check(col_writes):
    """Why this plan's column entries must not be executed, or [].

    Static only, judged against this module's table rather than anything in the
    file, so a plan edited after `gen` wrote it is refused here, while walking away
    is still free.
    """
    problems = []
    for num, w in enumerate(col_writes, 1):
        problems.extend("column write %d (row %s): %s"
                        % (num, w.get("row"), m)
                        for m in columnfuses.static_problems(w))
    # entries for one row must chain: the second one's before has to be the first
    # one's after, or the plan was assembled from two snapshots
    seen = {}
    for num, w in enumerate(col_writes, 1):
        row = w.get("row")
        if row is None:
            continue
        if row in seen and seen[row] != w.get("before"):
            problems.append(
                "column write %d (row %d): before 0x%08x does not continue the "
                "chain left by the plan's earlier write to this row (0x%08x)"
                % (num, row, w.get("before"), seen[row]))
        seen[row] = w.get("after")
    return problems


def _column_prewrite(plan, dump, rd, wr, log, **kw):
    """Re-read the column rows on the card; return the entries already burnt.

    Returns (set_of_done_entry_numbers, live_row_values, 0) to proceed, or
    (None, None, rc) to refuse. What the card may legitimately read is the
    snapshot's value or any value this plan itself passes through on the way to its
    last one, so a chain of values per row is walked: one row is written once per
    bit. Anything else means somebody else wrote that row.
    """
    entries = plan_col_entries(plan)
    snap = dump.get("ff_rows") or {}
    missing = sorted(set(w["row"] for w in entries)
                     - set(k for k, v in snap.items() if v is not None))
    if missing:
        log("REFUSED: the dump does not carry factory rows %s, so no column write "
            "can be re-checked against it (capture all 512 rows and mergeff)"
            % ", ".join(str(r) for r in missing))
        return None, None, 1
    chains, order = {}, []
    for num, w in enumerate(entries, 1):
        row = w["row"]
        if row not in chains:
            chains[row] = [snap[row]]
            order.append(row)
        if chains[row][-1] != w["before"]:
            log("REFUSED: column write %d (row %d) was derived from 0x%08x, but "
                "the previous write to that row leaves it at 0x%08x -- the plan "
                "does not chain; regenerate it from a fresh capture"
                % (num, row, w["before"], chains[row][-1]))
            return None, None, 1
        chains[row].append(w["after"])
    burnt = {}
    live_rows = {}
    for row in order:
        live = ffmacro.read_row(rd, wr, row, **kw)
        live_rows[row] = live
        if live not in chains[row]:
            log("REFUSED: column row %d reads 0x%08x, which is neither the "
                "snapshot's 0x%08x nor a value this plan itself passes through "
                "(%s) -- somebody else wrote this row, or the snapshot is stale: "
                "regenerate the plan"
                % (row, live, chains[row][0],
                   ", ".join("0x%08x" % v for v in chains[row][1:])))
            return None, None, 1
        burnt[row] = chains[row].index(live)     # entries already in the cells
        if burnt[row]:
            log("column row %d: %d of %d write(s) already present (row reads "
                "0x%08x); those entries will be skipped -- an interrupted run, "
                "resuming it is safe"
                % (row, burnt[row], len(chains[row]) - 1, live))
    # the card has to justify the write, not the plan file: the same eligibility
    # guards `gen` applied, run against what these rows read now and what they will
    # read when the last entry lands. Pair symmetry is judged on the final values so
    # that resuming a run that got one row of a pair in is still allowed.
    final = dict((row, chains[row][-1]) for row in order)
    state = dict(live_rows)
    state.update(final)
    for group in sorted(set(w["group"] for w in entries),
                        key=columnfuses.ALL_KEYS.index):
        target = columnfuses.BY_TARGET_KEY.get(group)
        if target is None:
            continue                              # static_problems refused it
        absent = [r for r in target.rows if r not in state]
        problems = ([] if absent else
                    [p for guard in target.guards
                     for p in guard(list(target.rows), state)]
                    + columnfuses._symmetric(list(target.rows), state,
                                             target.bit))
        if absent:
            problems = ["%s names rows %s but this plan does not write them all: "
                        "one half of a redundancy pair is the state no later round "
                        "can repair" % (group, " and ".join(str(r)
                                                            for r in target.rows))]
        if problems:
            for msg in problems:
                log("REFUSED: %s" % msg)
            return None, None, 1
    done = set()
    seen = {}
    for num, w in enumerate(entries, 1):
        i = seen.get(w["row"], 0)
        seen[w["row"]] = i + 1
        if i < burnt[w["row"]]:
            done.add(num)
    return done, live_rows, 0


def plan_col_entries(plan):
    """This plan's column entries, in the order they must be executed."""
    return [dict(w) for w in (plan.get("column") or ())]


def cmd_status(rd, log=print):
    st = ffmacro.status(rd)
    for name in sorted(st):
        log("%-16s 0x%08x" % (name, st[name]))
    if ffmacro.is_poisoned(st["FUSECTRL"]):
        log("=> POISONED: stop reads, cold-boot the card")
        return 3
    log("=> write window: %s" % ("OPEN" if ffmacro.in_write_window(st)
                                 else "closed"))
    return 0


def _identity_rows(plan):
    """Fields of this plan that rewrite the fused id, plus the new id."""
    keys = {key for rec in plan["burn"] for key in rec.get("fields") or ()}
    ids = [key for key in DEVID_KEYS if key in keys]
    if not ids:
        return None
    return ids, (plan.get("targets") or {}).get(ids[0])


def cmd_burn(rd, wr, plan_path, dump_path, rows=None, log=print,
             sleep=None, clock=None, force=False, confirm=None,
             allow_incomplete=False):
    loaded = _load_pair(plan_path, dump_path, log)
    if loaded is None:
        return 1
    plan, dump = loaded
    # A plan can be internally consistent and still not be the whole burn: the
    # records a family would have produced are absent whenever the snapshot could
    # not be asked about it, and every offline check below only judges what is
    # here. `gen` writes that gap into the file as `incomplete` for exactly this
    # moment, where the only cheap fix left is a re-capture and a new plan.
    gaps = [g for g in (plan.get("incomplete") or ()) if g]
    if gaps and not allow_incomplete:
        log("REFUSED: the plan's own analysis says it is incomplete (%s). sim and "
            "verify check the records that are here; they cannot see rows that were "
            "never generated, so a clean verification is not evidence that this burn "
            "order is whole. Re-capture the snapshot and regenerate; burn it as it "
            "stands only with --allow-incomplete, which says the gap is intended"
            % "; ".join(gaps))
        return 1
    if gaps:
        log("NOTICE: burning an incomplete plan as requested (--allow-incomplete): "
            "%s" % "; ".join(gaps))
    # The column entries are checked before the prompt and before the card is
    # touched: they are the part of the plan nothing can undo afterwards, and the
    # cheap failures (a delta with two bits in it, a row from the defect band, a
    # chain that does not close) have no reason to reach a live window.
    col_writes = plan_col_entries(plan)
    problems = _column_check(col_writes)
    for msg in problems:
        log("REFUSED: %s" % msg)
    if problems:
        return 1
    # The plan is the only place the cost of each record was written down, so
    # read it back out here: whoever holds a live card and a `YES` prompt is
    # exactly where "this row also changes what the card is" belongs.
    for msg in plan.get("warnings") or ():
        log("plan warning: %s" % msg)
    ident = _identity_rows(plan)
    if ident:
        ids, target = ident
        log("NOTICE: %s rewrite the fused device id to %s. From the next cold "
            "boot the chip itself is that id, so the card comes up only under "
            "a vBIOS that carries it -- flash the A100 80GB PCIe rom (after "
            "backing this card's own rom up), and keep a CH341A + SOP8 clip "
            "within reach: if the platform stops POSTing there is no in-band "
            "way back. Full capability + Gen4 needed neither these rows nor "
            "that flash." % ("/".join(ids), target))
    if col_writes:
        log("NOTICE: this plan also burns %d column fuse(s): %s, one bit per "
            "CMD_PROGRAM in factory rows %s, from the before-values printed "
            "below. No undo bit, no free RIR slot on this SKU to cover a mistake, "
            "and no rehearsal (`swiff` covers the FF pool only): stop this run "
            "rather than continue past anything unexpected here."
            % (len(col_writes),
               ", ".join(sorted(set(w["group"] for w in col_writes))),
               ", ".join(str(r) for r in sorted(set(w["row"]
                                                    for w in col_writes)))))
        for num, w in enumerate(col_writes, 1):
            log("  column %d: row %d  %s bit %d  delta 0x%08x  "
                "0x%08x -> 0x%08x"
                % (num, w["row"], w["name"], w["bit"], w["delta_mask"],
                   w["before"], w["after"]))
    res = simulate(dump, plan)
    for w in res["warnings"]:
        log("warn: %s" % w)
    if res["errors"]:
        for e in res["errors"]:
            log("REFUSED: %s" % e)
        return 1
    if confirm is not None and not confirm():
        log("aborted")
        return 2
    wanted = None
    if rows:
        try:
            wanted = wanted_rows(rows)
        except BadSnapshot as exc:
            log("REFUSED: %s" % exc)
            return 1
        unknown = wanted - {rec["row"] for rec in plan["burn"]} \
            - {w["row"] for w in col_writes}
        if unknown:
            log("REFUSED: rows %s not in plan" % sorted(unknown))
            return 1
    kw = {}
    if sleep is not None:
        kw["sleep"] = sleep
    if clock is not None:
        kw["clock"] = clock

    st = ffmacro.status(rd)
    if ffmacro.is_poisoned(st["FUSECTRL"]):
        log("REFUSED: controller poisoned (FUSECTRL=0x%08x); cold-boot first"
            % st["FUSECTRL"])
        return 3
    if not force and not ffmacro.in_write_window(st):
        log("REFUSED: not in write window: %s"
            % (ffmacro.armed_problems(rd, wr) or "idle/CRC/EFP/DSOV check"))
        return 1

    log("CMD_SENSE ...")
    ffmacro.sense(rd, wr, **kw)
    log("CMD_SENSE ok (DSOV=0, inside window)")
    already = set()
    col_done = set()
    live_rows = {}            # filled by the re-read below; empty under --force
    if not force:
        missing = {rec["row"] for rec in plan["burn"]} - \
                  {r for r in dump["ff_rows"]}
        if missing:
            log("REFUSED: dump does not cover rows %s" % sorted(missing))
            return 1
        for rec in plan["burn"]:
            live = ffmacro.read_row(rd, wr, rec["row"], **kw)
            snap = dump["ff_rows"].get(rec["row"])
            if live == snap:
                continue
            if live == int(rec["record"], 0):
                log("row %d already holds this record; will skip "
                    "(interrupted run? resuming is safe)" % rec["row"])
                already.add(rec["row"])
                continue
            log("REFUSED: row %d changed since snapshot "
                "(snapshot 0x%08x, live 0x%08x) -- regenerate the plan"
                % (rec["row"], snap, live))
            return 1
        log("snapshot matches card (%d rows re-read, %d already burned)"
            % (len(plan["burn"]), len(already)))
        if col_writes:
            col_done, live_rows, rc = _column_prewrite(
                plan, dump, rd, wr, log, **kw)
            if rc:
                return rc

    # Order: FF capability records, column writes, device-id rows last -- reordered
    # only when the plan has a column phase. If a column write has to be stopped,
    # the card must still answer 0x20c2/0x2082: that id is what the host-side
    # overrides are gated on and what keeps the machine usable.
    ff_recs = [rec for rec in plan["burn"]
               if wanted is None or rec["row"] in wanted]
    col_sel = [(num, w) for num, w in enumerate(col_writes, 1)
               if wanted is None or w["row"] in wanted]
    if wanted is not None and col_sel:
        # `--rows 6` on a plan carrying both halves of a pair is the one way to get
        # an irreversible half-burn out of a good plan file. Refusing is cheap to
        # work around and impossible to undo.
        touched = set(w["group"] for _num, w in col_sel)
        end = dict((r, (dump.get("ff_rows") or {}).get(r)) for r in
                   columnfuses.rows_needed(sorted(touched)))
        end.update(dict((r, v) for r, v in live_rows.items() if v is not None))
        for _num, w in col_sel:
            end[w["row"]] = w["after"]
        half = columnfuses.pairs_left_asymmetric(touched, end)
        for group, bit, left in half:
            log("REFUSED: --rows %s keeps the %s writes for rows %s and leaves "
                "rows %s without bit %d: a redundancy pair is burnt whole or not "
                "at all. Name the partner row too (an entry already in the cells "
                "is skipped by itself), or drop that group from --column and re-gen"
                % (rows, group,
                   " and ".join(str(r) for r in sorted(
                       w["row"] for _n, w in col_sel if w["group"] == group)),
                   " and ".join(str(r) for r in left), bit))
        if half:
            return 1
    id_idx = {i for i, rec in enumerate(ff_recs)
              if set(rec.get("fields") or ()) & _ID_FIELDS}
    if col_sel and id_idx:
        sequence = [("ff", [r for i, r in enumerate(ff_recs) if i not in id_idx]),
                    ("column", col_sel),
                    ("ff", [r for i, r in enumerate(ff_recs) if i in id_idx])]
        log("order: %d capability record(s), then %d column write(s), then the %d "
            "device-id record(s) last, so a stopped column write cannot find the "
            "card already rebranded"
            % (len(sequence[0][1]), len(col_sel), len(sequence[2][1])))
    else:
        sequence = [("ff", ff_recs), ("column", col_sel)]

    try:
        log("arm (SBFE shadow + WDATA_WR_SECURE) ...")
        ffmacro.arm(rd, wr)
        done = 0
        done_col = 0
        for kind, items in sequence:
            if not items:
                continue
            if kind == "ff":
                log("-- FF records (%d) --" % len(items))
            else:
                log("-- column fuses (%d single-bit write(s)) --" % len(items))
            for item in items:
                if kind == "ff":
                    rec = item
                    if rec["row"] in already:
                        done += 1
                        log("row %3d: already burned, skipped (%s)"
                            % (rec["row"], ",".join(rec.get("fields", []))))
                        continue
                    record = int(rec["record"], 0)
                    got = ffmacro.program_row(rd, wr, rec["row"], record, **kw)
                    done += 1
                    log("row %3d: burned 0x%08x ok (%s)"
                        % (rec["row"], got, ",".join(rec.get("fields", []))))
                    continue
                num, w = item
                if num in col_done:
                    done_col += 1
                    log("column row %3d: %s bit %d already burnt, skipped"
                        % (w["row"], w["name"], w["bit"]))
                    continue
                got = ffmacro.program_column_row(
                    rd, wr, w["row"], w["delta_mask"], w["before"], **kw)
                done_col += 1
                log("column row %3d: burned %s bit %d (delta 0x%08x), row now "
                    "0x%08x -- verify after the cold boot"
                    % (w["row"], w["name"], w["bit"], w["delta_mask"], got))
    except ffmacro.FuseControllerError as exc:
        log("ABORT: %s" % exc)
        log("treat the card as suspect: stop all BAR0 reads, cold-boot, "
            "then re-check with `status` (docs/BURNING.md)")
        if col_done or done_col:
            log("NOTE: column fuse writes are not undoable and cannot be "
                "rehearsed: before anything else, read back rows %s and compare "
                "them with the plan, so you know which bit is in"
                % ", ".join(str(r) for r in sorted(set(w["row"]
                                                       for w in col_writes))))
        return 3
    st = ffmacro.status(rd)
    log("post: FUSECTRL=0x%08x FUSEDEBUG=0x%x CRC=0x%x DSOV=%d"
        % (st["FUSECTRL"], st["FUSEDEBUG"], st["CRC_STATUS"],
           st["DSOV_STATUS"]))
    log("done: %d/%d FF record(s)%s. Cold boot now, then re-run ffscan.sh: "
        "fingerprint must be unchanged, plan must shrink"
        % (done, len(plan["burn"]),
           (" and %d/%d column write(s)" % (done_col, len(col_writes)))
           if col_writes else ""))
    if col_writes:
        for note in columnfuses.readback_notes(
                sorted(set(w["group"] for w in col_writes),
                       key=columnfuses.ALL_KEYS.index)):
            log("judgement after the cold boot, with no unlocker running: %s"
                % note)
    return 0


def cmd_swiff(rd, wr, plan_path, dump_path=None, rows=None, log=print,
              sleep=None, clock=None, confirm=None):
    """Rehearse a plan without destroying anything: apply its records as IFF
    fuses for this boot (see ffmacro.swiff_apply).

    Same records and the same window requirement as `burn`, but nothing is
    programmed: a cold boot puts the card back exactly as it was. The IFF window
    holds one row per record (488-507 on a factory card, read from IFF_RECORD), so
    a plan longer than that cannot be rehearsed whole.

    The plan's column half cannot be rehearsed here at all: an IFF record addresses
    the FF pool, not a factory row, so `plan["column"]` is reported and left alone.

    Whether the card then *behaves* as if the records were burnt is the experiment:
    run it, check deviceQuery / memory size / link width, then cold boot to undo.
    """
    try:
        plan = load_plan(plan_path)
    except BadSnapshot as exc:
        log("REFUSED: plan unreadable: %s" % exc)
        return 1
    recs = list(plan.get("burn") or ())
    if rows:
        try:
            wanted = wanted_rows(rows)
        except BadSnapshot as exc:
            log("REFUSED: %s" % exc)
            return 1
        recs = [r for r in recs if r["row"] in wanted]
    if plan.get("column") and not rows:
        log("note: this plan carries %d column write(s); SW-IFF cannot rehearse "
            "them (an IFF record addresses the FF pool, not a factory row), so "
            "what follows is a rehearsal of the FF half only"
            % len(plan["column"]))
    if not recs:
        log("REFUSED: plan has no records to apply")
        return 1
    window_rows = None
    if dump_path:
        try:
            window_rows = load_dump(dump_path)["ff_rows"]
        except BadSnapshot as exc:
            log("REFUSED: dump unreadable: %s" % exc)
            return 1
    else:
        log("note: no --dump, so IFF window occupancy is not checked")
    if confirm is not None and not confirm():
        log("aborted")
        return 2
    kw = {}
    if sleep is not None:
        kw["sleep"] = sleep
    if clock is not None:
        kw["clock"] = clock
    try:
        applied = ffmacro.swiff_apply(
            rd, wr, [int(r["record"], 0) for r in recs],
            rows=window_rows, **kw)
    except ffmacro.FuseControllerError as exc:
        log("ABORT: %s" % exc)
        return 3
    for row, record in applied:
        log("iff row %3d <= 0x%08x (volatile)" % (row, record))
    log("done: %d record(s) live for this boot only. Check the card now "
        "(deviceQuery / memory size / link width); a cold boot removes all of "
        "it -- nothing here was burnt" % len(applied))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ffcalc.burntool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("status")
    sp.add_argument("--bdf")
    bp = sub.add_parser("burn")
    bp.add_argument("plan")
    bp.add_argument("--dump", required=True)
    bp.add_argument("--bdf")
    bp.add_argument("--rows", help="subset, e.g. '315' for a first test row "
                                   "(row numbers as the snapshot writes them: "
                                   "a leading zero is decimal). Names both "
                                   "halves of a plan: FF rows 222-487 and the "
                                   "factory rows a column write lives in, so "
                                   "--rows 315 defers the plan's column writes "
                                   "and --rows 6,7 burns only those")
    bp.add_argument("--force", action="store_true",
                    help="skip live-snapshot re-match (NOT recommended, and on a "
                         "plan with column writes it removes the only check that "
                         "an irreversible delta was derived from what the card "
                         "actually reads)")
    bp.add_argument("--yes", action="store_true")
    bp.add_argument("--allow-incomplete", action="store_true",
                    help="burn a plan whose own analysis reports a family it could "
                         "not check (`incomplete` in the plan file); the default is "
                         "to refuse and send the snapshot back to be re-captured")
    sw = sub.add_parser("swiff", help="apply a plan as volatile IFF fuses")
    sw.add_argument("plan")
    sw.add_argument("--dump", help="card snapshot, to skip occupied window rows")
    sw.add_argument("--bdf")
    sw.add_argument("--rows", help="subset of the plan's rows")
    sw.add_argument("--yes", action="store_true")
    args = ap.parse_args(argv)

    # `status` only ever reads, so it maps the BAR read-only: the burn and the
    # SW-IFF verbs are the only paths that ask the kernel for a writable
    # mapping, which is what makes "these two verbs can change the card" true
    # at the OS level and not only in the code.
    bdf, mm = open_bar0(args.bdf, writable=args.cmd in ("burn", "swiff"))
    r = functools.partial(_rd, mm)
    w = functools.partial(_wr, mm)
    print("card at %s" % bdf)
    if args.cmd == "status":
        return cmd_status(r)

    verb = "burn" if args.cmd == "burn" else "apply (IFF, volatile)"

    def confirm():
        extra = ""
        if args.cmd == "burn":
            try:
                loaded = load_plan(args.plan)
            except BadSnapshot:
                loaded = None
            if loaded and loaded.get("column"):
                extra = (" including %d IRREVERSIBLE column fuse write(s) "
                         "(factory rows %s: factory OTP, one 0->1 per "
                         "cell, nothing after this can undo it)"
                         % (len(loaded["column"]),
                            ", ".join(str(x["row"])
                                      for x in loaded["column"])))
        ans = input("%s %s%s onto %s? type YES to continue: "
                    % (verb, args.plan, extra, bdf))
        return ans.strip() == "YES"

    if args.cmd == "swiff":
        return cmd_swiff(r, w, args.plan, dump_path=args.dump, rows=args.rows,
                         confirm=None if args.yes else confirm)
    return cmd_burn(r, w, args.plan, args.dump, rows=args.rows,
                    force=args.force, confirm=None if args.yes else confirm,
                    allow_incomplete=args.allow_incomplete)


if __name__ == "__main__":
    sys.exit(main())
