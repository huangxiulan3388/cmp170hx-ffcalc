from . import columnfuses, ffrecord, ffrows, hardrows, reconfig
from .analyze import free_ff_rows, replay_blocks, used_ff_rows
from .optionmap import (BY_KEY, FIELDS, FF_ROW_MAX, FF_ROW_MIN,
                        RECONFIG_BLOCKS, decode_field)


def simulate(dump, plan_obj):
    errors = []
    warnings = []
    for idfield in ("uuid", "fingerprint"):
        p, d = plan_obj.get(idfield), dump.get(idfield)
        if p and d and p != d:
            errors.append("plan %s %s does not match card %s"
                          % (idfield, p, d))
    state, missing = ffrows.coverage(dump)
    if state != "complete":
        errors.append(
            "ff rows readout %s (%d of %d FF rows unknown): row occupancy "
            "and old values cannot be verified -- how to fix: %s"
            % (state, len(missing), ffrows.N_FF_ROWS, ffrows.GUIDANCE))
        return {"table": [], "errors": errors, "warnings": warnings,
                "pending": [], "reconfig": None, "column": None,
                "ff_rows_used_after": None}
    base = {c: dict(b) for c, b in replay_blocks(dump).items()}
    after = {c: dict(b) for c, b in base.items()}
    used = set(used_ff_rows(dump))
    free = set(free_ff_rows(dump))

    for rec in plan_obj["burn"]:
        row = rec["row"]
        chain, blk = rec["chain"], rec["block"]
        data = int(rec["new"], 0)
        enc = int(rec["record"], 0)
        if ffrecord.encode(chain, blk, data) != enc:
            errors.append("row %d: record 0x%08x does not match chain/block/data"
                          % (row, enc))
        if not FF_ROW_MIN <= row <= FF_ROW_MAX:
            errors.append("row %d outside FF range" % row)
        elif row in used:
            errors.append("row %d already burned" % row)
        if row in [r["row"] for r in plan_obj["burn"]
                   if r is not rec and r["row"] == row]:
            errors.append("row %d used by two planned records" % row)
        if row not in free:
            errors.append("row %d is not a free FF row in the dump" % row)
        if int(rec.get("old"), 0) != base.get(chain, {}).get(blk, 0):
            errors.append("row %d: planned old 0x%04x != replayed 0x%04x"
                          % (row, int(rec["old"], 0),
                             base.get(chain, {}).get(blk, 0)))
        after.setdefault(chain, {})[blk] = data

    merged = dict(dump["ff_rows"])
    for rec in plan_obj["burn"]:
        merged[rec["row"]] = int(rec["record"], 0)

    # ---- the column half: one-bit deltas in the factory rows ------------------
    # Replayed like the FF records, because a plan file is data and not an
    # authority: every entry is re-checked against this table's allowlist, and the
    # before/after chain has to close against both the snapshot and the previous
    # entry.
    col_writes = list(plan_obj.get("column") or ())
    col_state = {}
    for num, w in enumerate(col_writes, 1):
        row = w.get("row")
        errs = columnfuses.static_problems(w)
        if errs:
            errors.extend("column write %d (row %s): %s" % (num, row, m)
                          for m in errs)
            continue
        if row not in col_state:
            have = (dump.get("ff_rows") or {}).get(row)
            if have is None:
                errors.append(
                    "column write %d (row %d): this snapshot does not carry that "
                    "factory row, so its before-value cannot be checked -- "
                    "re-capture all 512 rows and merge them (ffcalc mergeff)"
                    % (num, row))
                continue
            col_state[row] = have
        if col_state[row] != w["before"]:
            chained = any(o.get("row") == row for o in col_writes[:num - 1])
            errors.append(
                "column write %d (row %d): planned before 0x%08x, but %s 0x%08x "
                "-- the row is not what this plan was derived from (a stale "
                "snapshot, or entries reordered or copied from another card)"
                % (num, row, w["before"],
                   "this plan's own previous write left" if chained
                   else "this snapshot reads",
                   col_state[row]))
            continue
        col_state[row] = w["after"]
    # one half of a redundancy pair is the state the eligibility gate refuses to
    # write into and no later round can repair, so both directions are checked: the
    # pair this plan never writes to, and the pair it writes to and still leaves
    # without the bit.
    written = {}
    for w in col_writes:
        written.setdefault(w.get("group"), set()).add(w.get("row"))
    final = dict(dump.get("ff_rows") or {})
    final.update(col_state)
    for group, bit, left in columnfuses.pairs_left_asymmetric(written, final):
        errors.append(
            "%s: this plan writes %s but leaves rows %s without bit %d, so the "
            "pair ends asymmetric -- the state the planner refuses to write into "
            "and the state no later round can repair, because the eligibility gate "
            "cannot tell your half-written pair from somebody else's. Burn both "
            "rows of the pair in the same window"
            % (group, " and ".join(str(r) for r in sorted(written[group])) or
               "nothing yet", " and ".join(str(r) for r in left), bit))
    if col_writes:
        warnings.append(
            "%d column write(s) in this plan (factory rows %s): irreversible, and "
            "unlike the FF records above they have no rehearsal -- `burntool swiff` "
            "covers the FF pool only, so nothing here can be tried and undone"
            % (len(col_writes),
               ", ".join(str(r) for r in sorted(set(w.get("row")
                                                    for w in col_writes)))))

    # A RECONFIG record is the one kind of record in a burn file whose value is not
    # a target somebody chose but a claim about this card's silicon, so it is
    # re-derived here instead of trusted: inside Chain-1 blk24..28 a record may only
    # move bits this snapshot's three readouts attribute to a fused RECONFIG TPC
    # disable. That is the rule that keeps a record copied from another card's plan,
    # or from this card's older snapshot, from being burnt blind -- the pool shifts,
    # the bytes do not follow, and the row is gone either way.
    rc = reconfig.analyze(dump, base)
    for rec in plan_obj["burn"]:
        errors.extend(reconfig.check_record(rc, rec["chain"], rec["block"],
                                            int(rec["old"], 0),
                                            int(rec["new"], 0)))

    # The same SM numbers `report` and `gen` show, narrowed to what THIS plan
    # clears: a plan that carries one of the two RECONFIG blocks has to say so, and
    # an operator comparing `sim` with the card after the burn is looking at the
    # boot where the driver-side override stopped, not at today's count.
    words = dump.get("option_words") or {}
    cleared = {}
    for rec in plan_obj["burn"]:
        if rec["chain"] == 1 and rec["block"] in RECONFIG_BLOCKS:
            old, new = int(rec["old"], 0), int(rec["new"], 0)
            cleared[rec["block"]] = ((cleared.get(rec["block"], 0)
                                      | ((old ^ new) & ~new)) & 0xffff)

    def decode(blocks):
        return {f.key: decode_field(blocks, f) for f in FIELDS}

    cur = decode(base)
    new = decode(after)
    targets = {k: int(v, 0) for k, v in plan_obj["targets"].items()}

    gpc_def = (words.get("gpc_defective") or 0) & 0xff
    reconfig_section = reconfig.section(
        reconfig.planned_view(rc, cleared),
        ((words.get("gpc_disable") or 0) | gpc_def) & 0xff,
        ((targets.get("gpc_disable", words.get("gpc_disable") or 0))
         | gpc_def) & 0xff)
    # What THIS plan carries, which is the narrower question than what the card
    # justifies: a plan with only one of the two blocks in it buys half the gain.
    reconfig_section["asked"] = sorted(
        key for key in reconfig_section["keys"] if key in targets)

    table = []
    pending = []
    burned_keys = {k for rec in plan_obj["burn"] for k in rec["fields"]}
    for f in FIELDS:
        if f.key in cur or f.key in new:
            changed = cur.get(f.key) != new.get(f.key)
            table.append({
                "key": f.key, "name": f.name, "chain": f.chain,
                "bit": "%d+%d" % (f.bit, f.width),
                "before": "0x%x" % cur.get(f.key, 0),
                "after": "0x%x" % new.get(f.key, 0),
                "changed": changed,
            })
            if changed and f.key in targets and new.get(f.key) != targets[f.key]:
                errors.append("%s: after=0x%x != target 0x%x"
                              % (f.key, new.get(f.key), targets[f.key]))
            if not changed and f.key in targets and \
                    cur.get(f.key, 0) != targets[f.key]:
                if f.key in burned_keys:
                    errors.append("%s: burned but still != target 0x%x"
                                  % (f.key, targets[f.key]))
                else:
                    pending.append(f.key)

    for f in FIELDS:
        if f.opt_in:
            continue
        if f.key in burned_keys or f.key in targets:
            continue
        if cur.get(f.key, 0) != new.get(f.key, 0):
            errors.append("%s: collateral change 0x%x -> 0x%x"
                          % (f.key, cur[f.key], new[f.key]))

    # The four FB disable words have to describe one geometry after this plan too.
    # `gen` refuses such a plan (see hardrows.InconsistentFbWords); a hand-made burn
    # file, or one produced before the gate existed, gets caught here instead of at
    # the next cold boot. Only when this plan is what breaks the property: a card
    # that arrived mid-experiment is not this plan's mistake.
    fb_now = hardrows.disable_consistency(cur)
    fb_after = hardrows.disable_consistency(new)
    if fb_now.get("consistent") and not fb_after["consistent"]:
        errors.append(
            "FB disable words do not mark one FBP set after this plan (%s): a "
            "partition whose FB fabric disagrees with it has no hardware behind it "
            "-- set all four words in the same plan (fbp_disable 0x%x is 0x%x in "
            "the 24-bit ones)"
            % (hardrows.fmt_fbp_sets(fb_after["sets"]), fb_after["reference"],
               hardrows.expand_per_fbp(fb_after["reference"])))

    free_after = len(free) - len(plan_obj["burn"])
    if free_after < 0:
        errors.append("plan does not fit in free FF rows")
    warnings.append("%d of %d free FF rows consumed; %d left for corrections"
                    % (len(plan_obj["burn"]), len(free), free_after))
    return {"table": table, "errors": errors, "warnings": warnings,
            "pending": pending,
            "reconfig": reconfig_section,
            # what the column half leaves in the factory rows, for `cli sim`
            "column": {"writes": len(col_writes),
                       "groups": sorted(set(w.get("group") for w in col_writes),
                                        key=lambda g: columnfuses.ALL_KEYS.index(g)
                                        if g in columnfuses.BY_TARGET_KEY else 0),
                       "rows_after": dict(col_state)} if col_writes else None,
            "ff_rows_used_after": len(used) + len(plan_obj["burn"])}
