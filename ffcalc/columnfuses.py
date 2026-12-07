"""Column fuses: the single-bit deltas in the factory rows 0..221.

Three capabilities cannot be bought with an FF record, because their bits are not
in the FF pool: they sit in the factory OTP rows ``FUSEADDR`` addresses directly
(0..221, the hard rows; the enable/undo pairs in them are the *column fuses*).

===================  =========================================  ============
capability           bit                                        rows
===================  =========================================  ============
FP64 at full rate    ``OPT_SM_SPEED_SELECT_DP_CONTROL`` b27     6, 7
DRAM hardware ECC    ``OPT_ECC_EN`` b28                         6, 7
HW row remapper      ``OPT_ROW_REMAPPER_EN`` b5                 48, 49
===================  =========================================  ============

Every host-side stand-in for them is a volatile write the unlocker performs once per
boot, gated on ``0x20c2``/``0x2082`` (``docs/BURNING.md`` sec 8). The RIR table that
could shadow a hard row reads full on this SKU (``rir.py``), and an IFF record
addresses the FF pool, so ``burntool swiff`` cannot rehearse one. What is left is
``CMD_PROGRAM`` at ``FUSEADDR=<row>`` with a one-bit word in ``FUSEWDATA``:
irreversible, no undo bit. Hence the rules enforced here, taken from the two tools
repos: one bit per write, per row; never copy between a redundancy pair
(``hardrows.COPY_MISMATCH_ROWS``); static denial of control rows 0/1, the
defect-mask band 16..47 and ``OPT_ECC_EN_CONTROL``; and the pair must agree about
the written bit before the write.

Emission is opt-in (``gen --column fp64,ecc,row-remap``); a default plan never
touches rows 0..221. Bits this tool does not offer are in :data:`RESERVED`, which
``report`` prints as reserved rather than as refused. Group names and the plan-file
shape follow ``cmp170hx-8gb-vfi-tools``' ``ffcheck.COLUMN_ALLOWLIST`` /
``column_writes``, so a plan written here can be judged by that repo's
``validate_column_write_static()``.
"""
from . import ffrows, hardrows
from .optionmap import FF_ROW_MIN

COLUMN_ROW_MIN = 0
COLUMN_ROW_MAX = FF_ROW_MIN - 1                     # 221

#: rows 0/1 are the control words, 16..47 carry the ``*_DEFECTIVE`` masks that
#: ``hardrows`` only partly locates (``tpc_gpc2_defective``'s only surviving
#: position is row 22 bits 11..18), so a write in that band risks a dead unit.
DENY_COLUMN_ROWS = frozenset((0, 1)) | frozenset(range(16, 48))

#: denied inside otherwise writable rows: ``OPT_ECC_EN_CONTROL``
DENY_COLUMN_ROW_BITS = frozenset(((6, 29), (7, 29)))

#: cold-boot judgement per target, as ``(reading, expected)``, taken with no
#: host-side override running
READBACK = {
    "col_fp64": [("ss_dp", "0x0"), ("feat_readout_1 & 0x40", "0x0")],
    "col_ecc": [("opt_ecc_en", "0x1"), ("ecc_ctrl", "0x41")],
    "col_row_remap": [("nvidia-smi -q -d ECC: Remapped Rows", "not N/A")],
}

#: how much each claim is worth, said where the irreversible request is made
EVIDENCE = {
    "col_fp64": (
        "evidence: verified on silicon by the community lab, and the conversion "
        "report measures 18.5-19.7 TFLOPS of FP64 on 124 SMs after burning it. "
        "This repo has not burnt it; what it measured is the negative half -- with "
        "the two rate-select rows burnt and no override running, ss_* read 0 and "
        "FEAT_READOUT_1 holds only bit 6. No FF record substitutes: chain2 "
        "blk81[10:8] reads the same value and is a different word"),
    "col_ecc": (
        "evidence: verified on silicon by the community lab. This repo has not "
        "burnt it and has no card with fuse ECC enabled to compare bit order or "
        "polarity against (docs/BURNING.md sec 12)"),
    "col_row_remap": (
        "evidence: verified on silicon by the community lab; this repo has not "
        "burnt it. The remapper is worth what the InfoROM's RRL table is: both "
        "cards here read 'Remapped Rows: N/A', which is the missing table"),
}


class ColumnRefused(hardrows.PlanRefused):
    """A column write this snapshot does not justify, or that cannot be checked.

    Raised out of :func:`ffcalc.generate.plan` so ``gen`` writes no file.
    """


def _requires_set(bit, name, why):
    def guard(rows, values):
        if any(((values[r] >> bit) & 1) == 0 for r in rows):
            return ["%s (bit %d) reads %s across rows %s, want 1 in both: %s"
                    % (name, bit,
                       "/".join(str((values[r] >> bit) & 1) for r in rows),
                       " and ".join(str(r) for r in rows), why)]
        return []
    return guard


def _forbids_set(bit, name, why):
    def guard(rows, values):
        if any((values[r] >> bit) & 1 for r in rows):
            return ["%s (bit %d) is already set in rows %s: %s"
                    % (name, bit, " and ".join(str(r) for r in rows), why)]
        return []
    return guard


class Target(object):
    """One enable bit, the rows that redundantly carry it, and its gate.

    ``guards`` are ``(rows, values) -> [reasons]``; the target's own bit is always
    symmetry-checked across ``rows``.
    """

    __slots__ = ("key", "name", "rows", "bit", "guards", "why")

    def __init__(self, key, name, rows, bit, guards=(), why=""):
        self.key = key
        self.name = name
        self.rows = tuple(rows)
        self.bit = bit
        self.guards = tuple(guards)
        self.why = why

    @property
    def delta(self):
        return 1 << self.bit

    def __repr__(self):
        return "<Target %s rows%s bit%d>" % (self.key, self.rows, self.bit)


TARGETS = (
    Target("col_fp64", "OPT_SM_SPEED_SELECT_DP_CONTROL", (6, 7), 27,
           guards=(_requires_set(26, "OPT_SM_SPEED_SELECT_DP",
                                 "an undo bit means nothing where the select it "
                                 "undoes is not fused on; the lab reads b26=1 on "
                                 "every 8 GB die it sampled"),),
           why="undoes the FP64 double-precision rate throttle"),
    Target("col_ecc", "OPT_ECC_EN", (6, 7), 28,
           guards=(_forbids_set(29, "OPT_ECC_EN_CONTROL",
                                "with the control bit burnt ECC is locked off for "
                                "good and this write brings nothing; every snapshot "
                                "in cards/ reads 0 here"),),
           why="HBM side-band ECC; capacity is unaffected"),
    Target("col_row_remap", "OPT_ROW_REMAPPER_EN", (48, 49), 5,
           why="hardware row remapper (8 spare rows per bank, self-healing on "
               "Xid 63); the table it remaps against is in the InfoROM"),
)

BY_TARGET_KEY = dict((t.key, t) for t in TARGETS)

#: hard-row bits this tool does not write, and why. They are a judgement to hand
#: to the operator, not a plan: ``report`` prints this list, ``gen`` never offers it.
RESERVED = (
    {"key": "col_opengl", "name": "OPT_OPENGL_EN", "rows": (6, 7), "bit": 18,
     "reason": "no use on a headless accelerator; the lab lists it as "
               "Community/Contested and does not recommend it"},
    {"key": "opengl_control", "name": "OPT_OPENGL_EN_CONTROL",
     "rows": (6, 7), "bit": 19,
     "reason": "the kill switch for OPT_OPENGL_EN: read as a "
               "precondition like bit 29, never written"},
    {"key": "col_vgpu", "name": "OPT_VGX_EN", "rows": (22, 23), "bit": 19,
     "reason": "rows 16..47 carry the *_DEFECTIVE masks and this tool writes "
               "nothing in that band; vGPU also needs a licence"},
    {"key": "col_ttu", "name": "OPT_TTU_EN", "rows": (2, 3), "bit": 21,
     "reason": "TTU/poison semantics unverified on this bench and nothing here "
               "measures a gain from it"},
    {"key": "ecc_control", "name": "OPT_ECC_EN_CONTROL", "rows": (6, 7), "bit": 29,
     "reason": "the kill switch for OPT_ECC_EN: burning it makes fuse-level ECC "
               "unreachable, so it is read as a precondition and never written"},
)

BY_RESERVED_KEY = dict((r["key"], r) for r in RESERVED)

#: what the operator types; canonical names are the other repo's group names
ALIASES = {
    "fp64": "col_fp64", "dp": "col_fp64", "col_fp64": "col_fp64",
    "ecc": "col_ecc", "dram_ecc": "col_ecc", "col_ecc": "col_ecc",
    "row_remap": "col_row_remap", "row-remap": "col_row_remap",
    "remap": "col_row_remap", "col_row_remap": "col_row_remap",
}

ALL_KEYS = tuple(t.key for t in TARGETS)


def expand(spec):
    """``"fp64,ecc"`` / ``["col_ecc"]`` / ``"all"`` -> canonical keys, table order.

    Order is the table's, so a plan regenerated from one snapshot is byte-identical
    whatever the flag looked like.
    """
    if spec is None:
        return ()
    if isinstance(spec, str):
        spec = spec.split(",")
    out = []
    for item in spec:
        item = item.strip()
        if not item:
            continue
        if item in ("all", "*"):
            out.extend(ALL_KEYS)
            continue
        key = ALIASES.get(item)
        if key is None:
            probe = item.replace("-", "_")
            hit = [r for r in RESERVED
                   if probe in (r["key"], r["name"],
                                r["key"].replace("col_", ""))]
            if hit:
                raise ValueError(
                    "column fuse %s (%s) is reserved, not offered: %s. `report` "
                    "lists every reserved bit with its reading; docs/BURNING.md "
                    "sec 15" % (hit[0]["name"], hit[0]["key"], hit[0]["reason"]))
            raise ValueError(
                "unknown column fuse %r; this tool writes %s (reserved instead "
                "of offered: %s)"
                % (item, ", ".join(sorted(set(ALIASES))),
                   ", ".join(r["key"] for r in RESERVED)))
        out.append(key)
    return tuple(key for key in ALL_KEYS if key in out)


def rows_needed(keys=ALL_KEYS):
    """Every physical row a set of targets reads. Takes the `expand` grammar."""
    rows = set()
    for key in expand(keys):
        rows.update(BY_TARGET_KEY[key].rows)
    return sorted(rows)


def missing_rows(dump, keys):
    """Rows the targets need that this snapshot does not carry."""
    have = dump.get("ff_rows") or {}
    return [r for r in rows_needed(keys) if have.get(r) is None]


def _rows_not_read(dump, keys):
    missing = missing_rows(dump, keys)
    if not missing:
        return
    raise ColumnRefused(
        "cannot plan column fuse writes: this snapshot does not carry factory "
        "rows %s, so the current value of the bits is unknown and an irreversible "
        "0->1 would be issued blind. These rows are below the FF pool, at FUSEADDR "
        "0..%d. how to read them: capture all 512 physical rows with the fuse "
        "macro (CMD_READ; ffmacro.capture_rows reads 0..511 by default) and merge: "
        "python -m ffcalc mergeff cards/<uuid>.json ffrows.txt -- then regenerate "
        "the plan" % (ffrows.fmt_rows(missing), COLUMN_ROW_MAX))


def _symmetric(rows, values, bit):
    if len(set((values[r] >> bit) & 1 for r in rows)) > 1:
        return ["the pair disagrees about bit %d already (%s): a half-burnt pair "
                "is a state to stop at, not one to write into"
                % (bit, " ".join("row%d=0x%08x" % (r, values[r]) for r in rows))]
    return []


def pairs_left_asymmetric(groups, values):
    """Targets in `groups` whose pair does not end with the bit set in both rows.

    `values` must be what each row reads *after* the writes (a snapshot updated by
    the plan), or a row the writes fix reads as broken. Returns [(key, bit, rows)].
    """
    out = []
    for group in sorted(set(groups)):
        target = BY_TARGET_KEY.get(group)
        if target is None:
            continue
        left = [r for r in target.rows
                if r in values and not (values[r] >> target.bit) & 1]
        if left:
            out.append((target.key, target.bit, left))
    return out


def _problems(target, values):
    rows = list(target.rows)
    return _symmetric(rows, values, target.bit) + [
        p for guard in target.guards for p in guard(rows, values)]


def evaluate(dump, keys=None):
    """Per-target verdict for one snapshot: ``burnt`` / ``ready`` / ``refused``.

    Read-only, for ``report``: it never claims a bit is right, only what the rows
    say and whether a write would be permitted. ``missing`` is not "refused".
    """
    keys = expand(keys) if keys else ALL_KEYS
    have = dump.get("ff_rows") or {}
    rows = rows_needed(keys)
    out = {"keys": keys, "read": all(have.get(r) is not None for r in rows),
           "missing": [r for r in rows if have.get(r) is None],
           "rows": dict((r, have[r]) for r in rows
                        if have.get(r) is not None),
           "targets": [], "reserved": reserved(dump)}
    for key in keys:
        t = BY_TARGET_KEY[key]
        entry = {"key": key, "name": t.name, "rows": t.rows, "bit": t.bit,
                 "delta": t.delta, "values": None, "state": "unread",
                 "problems": [], "why": t.why}
        absent = [r for r in t.rows if have.get(r) is None]
        if absent:
            entry["problems"] = ["row(s) %s not in this snapshot"
                                 % ffrows.fmt_rows(absent)]
        else:
            vals = dict((r, have[r]) for r in t.rows)
            entry["values"] = vals
            problems = _problems(t, vals)
            entry["problems"] = problems
            if problems:
                entry["state"] = "refused"
            elif all((vals[r] >> t.bit) & 1 for r in t.rows):
                entry["state"] = "burnt"
            else:
                entry["state"] = "ready"
        out["targets"].append(entry)
    return out


def reserved(dump=None):
    """The hard-row bits this tool keeps off the plan, with this card's readings."""
    have = (dump or {}).get("ff_rows") or {}
    out = []
    for item in RESERVED:
        values = dict((r, have[r]) for r in item["rows"]
                      if have.get(r) is not None)
        out.append(dict(item, values=values or None,
                        burnt=bool(values) and all(
                            (values[r] >> item["bit"]) & 1 for r in values)))
    return out


def planned_writes(dump, keys):
    """The ordered single-bit writes for these targets: ``(writes, skipped)``.

    Sequential by design: each entry's ``before`` is the previous entry's
    ``after``, so two bits in row 6 say what row 6 reads in between and
    :func:`ffcalc.simulate.simulate` can replay the chain. A refused target raises
    :class:`ColumnRefused` -- a half-written column plan is a different burn, and
    the reason has to be seen before the file.
    """
    keys = expand(keys)
    if not keys:
        return [], []
    _rows_not_read(dump, keys)
    have = dump.get("ff_rows") or {}
    values = dict((r, have[r]) for r in rows_needed(keys))
    writes, skipped, refused = [], [], []
    for key in keys:
        t = BY_TARGET_KEY[key]
        problems = _problems(t, values)
        if problems:
            refused.append("%s refused: %s" % (key, "; ".join(problems)))
            continue
        if all((values[r] >> t.bit) & 1 for r in t.rows):
            skipped.append("%s: already burnt in rows %s, nothing to do"
                           % (key, " and ".join(str(r) for r in t.rows)))
            continue
        for r in t.rows:
            cur = values[r]
            if (cur >> t.bit) & 1:
                continue
            after = (cur | t.delta) & 0xFFFFFFFF
            writes.append({"group": key, "name": t.name, "row": r,
                           "bit": t.bit, "delta_mask": t.delta,
                           "before": cur, "after": after})
            values[r] = after
    if refused:
        raise ColumnRefused("; ".join(refused))
    return writes, skipped


def static_problems(write):
    """Judge one plan entry on its face, without the card or the snapshot.

    Re-derives the allowlist from this table instead of trusting the file, so a
    hand-edited plan cannot name row 22 or bit 29 and reach ``CMD_PROGRAM``.
    Shape-compatible with ``validate_column_write_static()``.
    """
    errs = []
    try:
        row, bit = write["row"], write["bit"]
        mask = write["delta_mask"]
        before, after = write["before"], write["after"]
    except (KeyError, TypeError) as exc:
        return ["column write entry is malformed (missing %s)" % exc]
    grp = write.get("group")
    t = BY_TARGET_KEY.get(grp)
    if t is None:
        errs.append("column write group %r is not one this tool knows (%s; "
                    "reserved: %s)"
                    % (grp, ", ".join(ALL_KEYS),
                       ", ".join(r["key"] for r in RESERVED)))
    if not isinstance(row, int) or not (COLUMN_ROW_MIN <= row <= COLUMN_ROW_MAX):
        errs.append("column write row %r outside the factory range %d..%d (the "
                    "FF pool starts at %d and takes records, not deltas)"
                    % (row, COLUMN_ROW_MIN, COLUMN_ROW_MAX, FF_ROW_MIN))
    if not isinstance(bit, int) or not (0 <= bit <= 31):
        errs.append("column write bit %r outside 0..31" % (bit,))
    elif mask != (1 << bit):
        errs.append("column write row %d bit %d: delta_mask 0x%08x is not the "
                    "single-bit 1<<%d -- a multi-bit delta is how a pair gets "
                    "half-burnt" % (row, bit, mask, bit))
    if row in DENY_COLUMN_ROWS:
        errs.append("column write row %d is on the static denial (rows 0/1 are "
                    "the control words, 16..47 carry the *_DEFECTIVE masks)"
                    % row)
    if (row, bit) in DENY_COLUMN_ROW_BITS or \
            (row in (6, 7) and (mask & (1 << 29))):
        errs.append("column write row %d bit %d touches OPT_ECC_EN_CONTROL: that "
                    "is the one bit that makes ECC unfixable" % (row, bit))
    if t is not None:
        if row not in t.rows:
            errs.append("column write group %s belongs in rows %s, not %d"
                        % (grp, " and ".join(str(r) for r in t.rows), row))
        if bit != t.bit:
            errs.append("column write group %s is %s at bit %d, not bit %d"
                        % (grp, t.name, t.bit, bit))
        elif write.get("name") != t.name:
            errs.append("column write name %r does not match %r"
                        % (write.get("name"), t.name))
    if isinstance(before, int) and isinstance(after, int) and isinstance(mask, int):
        if before & mask:
            errs.append("column write row %d: delta 0x%08x is already set in "
                        "before 0x%08x" % (row, mask, before))
        if after != ((before | mask) & 0xFFFFFFFF):
            errs.append("column write row %d: after 0x%08x != before|delta "
                        "0x%08x -- nothing else in the word may move"
                        % (row, after, (before | mask) & 0xFFFFFFFF))
    return errs


def readback_notes(keys):
    """What to measure after the cold boot, for these targets."""
    notes = []
    for key in expand(keys):
        pairs = ", ".join("%s == %s" % (name, want)
                          for name, want in READBACK.get(key, ()))
        if pairs:
            notes.append("%s: %s" % (key, pairs))
    return notes
