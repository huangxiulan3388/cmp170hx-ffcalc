"""Column fuses: the one-bit deltas into the factory rows, and what has to be true
before one of them is burnt.

The three writable bits (rows 6/7 bit 27, 6/7 bit 28, 48/49 bit 5) are the only
irreversible thing this tool does: no undo bit, no free RIR slot on an 8 GB SKU, no
SW-IFF rehearsal. So most of these tests are about *not* writing -- what the
planner, the static table, the fuse-macro verb and the card itself each refuse.

Row values are the measured ones from ``cards/``: rows 6/7 agree, rows 48/49 do not
(``hardrows.COPY_MISMATCH_ROWS``), which is why every delta is derived per row.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ffcalc import burntool, cli, columnfuses, ffmacro, hardrows
from ffcalc import dump as snapshot
from ffcalc.generate import plan
from ffcalc.optionmap import FF_ROW_MAX, FF_ROW_MIN
from ffcalc.simulate import simulate
from test_burnops import BurnBar

# Measured on this bench's three dies (docs/BURNING.md sec 8/12, and the
# `report` [Column fuses] section on any file in cards/).
R6 = R7 = 0x86500003          # b26 (the DP select) set, b27/b28/b29 clear
R48 = 0x000fdfd6              # b5 clear
R49 = 0xa62fdfd6              # the same field's redundant copy, a different word
MEASURED = {6: R6, 7: R7, 48: R48, 49: R49}


def quiet(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(list(argv))
    return rc, buf.getvalue()


def card(rows=None, words=None):
    """A snapshot: an untouched FF pool, and the factory rows the caller names.

    Rows are given as ``{6: 0x...}`` and unlisted rows read 0, which is what an
    unburnt row reads. The keys stay ints here: that is the shape the probe
    channel writes (``dump.normalize_rows`` accepts both shapes on the way in), and
    a lookup by int row is what the column code does. FF row 290 holds chain1
    blk19's record (data 0x4290), the ``old`` value the FF records below replay
    against.
    """
    ff = dict((r, 0) for r in range(512))
    ff[290] = 0x429004C1
    for row, value in (rows or {}).items():
        ff[row] = value
    return {"sku": "8gb", "source": "test", "uuid": "GPU-test",
            "fingerprint": "abc",
            # Through the snapshot codec, so the numbers are ints in both halves:
            # `plan()` and `simulate()` are handed this dict directly, and a
            # "0x..." left in option_words is a TypeError far from the cause.
            "ff_rows": snapshot.normalize_rows(ff, "test card"),
            "option_words": snapshot.normalize_words(
                {"fbp_disable": "0x0", "fbp_defective": "0x0"},
                "test card")}


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)
    return path


def column_entries(rows=None):
    """The six writes this bench's own snapshots justify, derived (not typed)."""
    writes, skipped = columnfuses.planned_writes(card(rows or MEASURED), "all")
    assert not skipped, skipped
    return writes


class ColumnBar(BurnBar):
    """A fuse controller whose rows are one-shot cells: a program only adds bits.

    The FF fake could replace the row, because :func:`ffmacro.program_row` will
    not touch a row that is not blank. A column write lands in a row that is
    already mostly full, and the assertion that matters is the pair together:
    ``FUSEWDATA`` carried the delta *alone*, and the row gained *exactly* that one
    bit. ``apply=False`` models a program that did not land, and ``close_window``
    models the window vanishing behind the write.
    """

    def __init__(self, *args, **kw):
        self.apply = kw.pop("apply", True)
        self.close_window = kw.pop("close_window", None)
        self.latch_ok = kw.pop("latch_ok", True)
        super(ColumnBar, self).__init__(*args, **kw)

    def wr(self, off, val):
        if off == ffmacro.FUSEADDR:
            self.addr = val if self.latch_ok else val + 1
            return
        if off == ffmacro.FUSEWDATA:
            self.wdata = val
            return
        if off == ffmacro.FUSECTRL:
            cmd = val & 0x1F
            if cmd == ffmacro.CMD_READ:
                self.data = self.rows.get(self.addr, 0)
            elif cmd == ffmacro.CMD_SENSE:
                self.reg[ffmacro.SBFE_SHADOW] = 1
                self.reg[ffmacro.EFP_STATUS] = 1
            elif cmd == ffmacro.CMD_PROGRAM:
                if self.addr == self.poison_row:
                    self.ctrl = 0xBADF510E
                    return
                if self.apply:
                    # OTP: the cells that are already burnt stay burnt.
                    self.rows[self.addr] = (self.rows.get(self.addr, 0)
                                            | self.wdata) & 0xFFFFFFFF
                self.programs.append((self.addr, self.wdata))
                if self.close_window is not None:
                    self.reg.update(self.close_window)
            return
        self.reg[off] = val


def armed(bar):
    """A card inside the write window, ready for arm() (see test_burnops)."""
    bar.reg[ffmacro.SBFE_SHADOW] = 0
    bar.reg[ffmacro.WDATA_WR_SECURE] = 0
    return bar


def noop(_s):
    pass


def zero_clock():
    return 0.0


KEYWORDS = ("col_fp64", "col_ecc", "col_row_remap")


class TestTargetTable(unittest.TestCase):
    """The table itself: coordinates, the menu, and the two guards' agreement."""

    def test_the_coordinates_are_the_measured_ones(self):
        """Nobody may 'fix' a row or bit number in passing: these four rows and
        three bits are what the community lab verified on silicon, and the whole
        safety case is that a delta goes to one known place."""
        self.assertEqual([t.key for t in columnfuses.TARGETS], list(KEYWORDS))
        self.assertEqual([(t.rows, t.bit, t.name) for t in columnfuses.TARGETS],
                         [((6, 7), 27, "OPT_SM_SPEED_SELECT_DP_CONTROL"),
                          ((6, 7), 28, "OPT_ECC_EN"),
                          ((48, 49), 5, "OPT_ROW_REMAPPER_EN")])

    def test_opengl_is_not_on_the_menu(self):
        """The other tools repo offers col_opengl; this one refuses to name it.
        A headless accelerator gains nothing from bit 18, and the lab marks it
        Community/Contested and never recommends it -- so it is two irreversible
        writes for zero, and asking for it is a typo until proven otherwise."""
        with self.assertRaises(ValueError) as cm:
            columnfuses.expand("opengl")
        self.assertIn("OPT_OPENGL_EN", str(cm.exception))
        self.assertNotIn("col_opengl", columnfuses.ALL_KEYS)

    def test_expand_orders_and_aliases_regardless_of_how_it_was_typed(self):
        self.assertEqual(columnfuses.expand("ecc,fp64"),
                         columnfuses.expand(["col_ecc", "fp64"]))
        self.assertEqual(columnfuses.expand("all"), KEYWORDS)
        self.assertEqual(columnfuses.expand("row-remap"), ("col_row_remap",))
        self.assertEqual(columnfuses.expand(""), ())

    def test_the_writer_and_the_planner_deny_the_same_things(self):
        """Two independent chances to stop a dead-card write, and the one test
        that keeps them saying the same thing: the planner refuses a plan, the
        macro refuses the command, and if only one of the two tables knows about
        row 22 then row 22 gets burnt."""
        self.assertEqual(ffmacro.DENY_COLUMN_ROWS, columnfuses.DENY_COLUMN_ROWS)
        self.assertEqual(ffmacro.DENY_COLUMN_ROW_BITS,
                         columnfuses.DENY_COLUMN_ROW_BITS)
        self.assertEqual(ffmacro.COLUMN_ROW_MAX, columnfuses.COLUMN_ROW_MAX)
        self.assertEqual(columnfuses.COLUMN_ROW_MAX, hardrows.FACTORY_ROW_MAX)
        self.assertEqual(ffmacro.COLUMN_ROW_MAX, ffmacro.FF_ROW_MIN - 1)


class TestEligibility(unittest.TestCase):
    """What the snapshot has to say before a bit may be written."""

    def test_the_measured_card_is_ready_for_exactly_six_writes(self):
        entries, skipped = columnfuses.planned_writes(card(MEASURED), "all")
        self.assertEqual(skipped, [])
        self.assertEqual([(e["group"], e["row"], e["bit"], e["delta_mask"])
                          for e in entries],
                         [("col_fp64", 6, 27, 1 << 27),
                          ("col_fp64", 7, 27, 1 << 27),
                          ("col_ecc", 6, 28, 1 << 28),
                          ("col_ecc", 7, 28, 1 << 28),
                          ("col_row_remap", 48, 5, 1 << 5),
                          ("col_row_remap", 49, 5, 1 << 5)])

    def test_two_bits_in_one_row_chain_rather_than_collide(self):
        """Rows 6 and 7 take two writes each. The second one's `before` is the
        first one's `after`, so the plan says what the row looks like in between
        and nothing downstream has to guess whether the pair of deltas is one
        command or two."""
        entries = column_entries()
        six = [e for e in entries if e["row"] == 6]
        self.assertEqual(len(six), 2)
        self.assertEqual(six[0]["before"], R6)
        self.assertEqual(six[0]["after"], R6 | (1 << 27))
        self.assertEqual(six[1]["before"], R6 | (1 << 27))
        self.assertEqual(six[1]["after"], R6 | (1 << 27) | (1 << 28))
        self.assertEqual(six[1]["after"] ^ six[1]["before"], 1 << 28)

    def test_the_asymmetric_pair_rows_are_derived_from_each_row_alone(self):
        """Rows 48/49 hold different words on every die here, and both bits are
        0. Deriving from one row and copying would burn the wrong value into the
        other, which is the mistake `COPY_MISMATCH_ROWS` exists to warn about."""
        entries = [e for e in column_entries() if e["group"] == "col_row_remap"]
        self.assertEqual([(e["before"], e["after"]) for e in entries],
                         [(R48, R48 | 32), (R49, R49 | 32)])
        self.assertNotEqual(entries[0]["before"], entries[1]["before"])

    def test_a_bit_already_burnt_is_skipped_and_said(self):
        rows = dict(MEASURED)
        rows[6] = R6 | (1 << 27)
        rows[7] = R7 | (1 << 27)
        entries, skipped = columnfuses.planned_writes(card(rows), "fp64")
        self.assertEqual(entries, [])
        self.assertEqual(len(skipped), 1)
        self.assertIn("already burnt", skipped[0])

    def test_ecc_control_bit_set_refuses_the_ecc_write_only(self):
        """Rows 6/7 bit 29 is OPT_ECC_EN_CONTROL: with it burnt, ECC is locked off
        for good, and burning bit 28 then brings nothing. The other two
        targets do not depend on it and must still be offered."""
        rows = dict(MEASURED)
        rows[7] = R7 | (1 << 29)
        with self.assertRaises(columnfuses.ColumnRefused) as cm:
            columnfuses.planned_writes(card(rows), "all")
        msg = str(cm.exception)
        self.assertIn("col_ecc refused", msg)
        self.assertIn("OPT_ECC_EN_CONTROL", msg)
        self.assertNotIn("col_fp64 refused", msg)
        entries = columnfuses.planned_writes(card(rows), "fp64,row-remap")[0]
        self.assertEqual([e["group"] for e in entries],
                         ["col_fp64", "col_fp64",
                          "col_row_remap", "col_row_remap"])

    def test_fp64_needs_the_select_it_undoes_to_be_fused_on(self):
        rows = dict(MEASURED)
        rows[6] = R6 & ~(1 << 26)
        with self.assertRaises(columnfuses.ColumnRefused) as cm:
            columnfuses.planned_writes(card(rows), "fp64")
        self.assertIn("OPT_SM_SPEED_SELECT_DP", str(cm.exception))

    def test_a_pair_that_already_disagrees_is_refused_not_repaired(self):
        """The tempting reading of an asymmetric pair is "write the other half and
        fix it". Refusing is what keeps a half-finished burn by someone else from
        being completed blind, and the state is unrecoverable either way: the
        eligibility gate cannot tell your write from theirs."""
        rows = dict(MEASURED)
        rows[7] = R7 | (1 << 27)
        with self.assertRaises(columnfuses.ColumnRefused) as cm:
            columnfuses.planned_writes(card(rows), "fp64")
        self.assertIn("disagrees about bit 27", str(cm.exception))

    def test_a_snapshot_without_the_factory_rows_is_not_an_eligible_card(self):
        """Refusing here is the whole point: an irreversible 0->1 derived from a
        row nobody read is not a smaller plan, it is a different mistake."""
        empty = card(MEASURED)
        for row in columnfuses.rows_needed("all"):
            del empty["ff_rows"][row]
        with self.assertRaises(columnfuses.ColumnRefused) as cm:
            columnfuses.planned_writes(empty, "all")
        self.assertIn("does not carry factory rows", str(cm.exception))
        self.assertIn("mergeff", str(cm.exception))
        self.assertEqual(columnfuses.missing_rows(empty, "all"),
                         [6, 7, 48, 49])

    def test_evaluate_reports_without_deciding(self):
        """`report` shows these three bits whether asked for or not, and must say
        "blocked" with a reason rather than leave the reader to infer it."""
        rows = dict(MEASURED)
        rows[6] = R6 | (1 << 28)
        rep = columnfuses.evaluate(card(rows))
        states = dict((t["key"], t["state"]) for t in rep["targets"])
        self.assertEqual(states["col_fp64"], "ready")
        # one half of the pair set: not "burnt", and refused as asymmetric
        self.assertEqual(states["col_ecc"], "refused")
        self.assertTrue(any("disagrees about bit 28" in p
                            for p in rep["targets"][1]["problems"]))
        unread = card(MEASURED)
        for row in columnfuses.rows_needed("all"):
            del unread["ff_rows"][row]
        rep2 = columnfuses.evaluate(unread)
        self.assertFalse(rep2["read"])
        self.assertEqual(rep2["missing"], [6, 7, 48, 49])
        self.assertEqual(set(t["state"] for t in rep2["targets"]), {"unread"})


class TestStaticTable(unittest.TestCase):
    """The allowlist, judged from the file alone: no card, no snapshot."""

    def problems(self, **over):
        entry = {"group": "col_ecc", "name": "OPT_ECC_EN", "row": 6, "bit": 28,
                 "delta_mask": 1 << 28, "before": R6, "after": R6 | (1 << 28)}
        entry.update(over)
        return columnfuses.static_problems(entry)

    def test_a_good_entry_has_no_complaint(self):
        self.assertEqual(self.problems(), [])

    def test_two_bits_in_one_delta_is_the_half_burnt_pair_waiting_to_happen(self):
        # The conversion tutorial's 0x18040000: OpenGL+FP64+ECC in one command.
        got = self.problems(bit=27, delta_mask=0x18040000, group="col_fp64",
                           name="OPT_SM_SPEED_SELECT_DP_CONTROL",
                           after=R6 | 0x18040000)
        self.assertTrue(any("is not the single-bit" in m for m in got), got)

    def test_the_defect_and_control_bands_are_unwritable(self):
        for row in (0, 1, 16, 22, 23, 47):
            got = [m for m in self.problems(row=row) if "static denial" in m]
            self.assertEqual(len(got), 1, (row, got))

    def test_ecc_en_control_is_named_not_just_denied(self):
        got = self.problems(bit=29, delta_mask=1 << 29)
        self.assertTrue(any("OPT_ECC_EN_CONTROL" in m for m in got), got)

    def test_the_group_must_match_the_row_and_bit_it_names(self):
        """Otherwise "col_ecc at row 22 bit 19" is a plan, and the group name is
        the only thing in the entry that says what the write is for."""
        self.assertTrue(self.problems(row=48, bit=5, group="col_fp64",
                                      after=R48 | 32))
        self.assertTrue(self.problems(name="OPT_ECC_EN", row=48, bit=5,
                                      group="col_row_remap", after=R48 | 32))

    def test_after_must_be_before_plus_the_delta_and_nothing_else(self):
        # 0x100, not 0x1: bit 0 of the measured rows is already burnt, and an
        # "extra bit" that is not extra would leave this test asserting nothing.
        self.assertTrue(any("nothing else in the word may move" in m
                            for m in self.problems(after=R6 | (1 << 28) | 0x100)))
        self.assertTrue(any("already set in before" in m
                            for m in self.problems(before=R6 | (1 << 28))))

    def test_rows_outside_the_factory_array_are_not_column_rows(self):
        self.assertTrue(any("outside the factory range" in m
                            for m in self.problems(row=222)))
        self.assertTrue(self.problems(group="col_other"))


class TestProgramColumnRow(unittest.TestCase):
    """The verb that issues CMD_PROGRAM for a factory row."""

    def burn(self, bar, row=6, delta=1 << 27, expect=R6):
        ffmacro.arm(bar.rd, bar.wr)
        return ffmacro.program_column_row(bar.rd, bar.wr, row, delta, expect,
                                          sleep=noop, clock=zero_clock)

    def test_writes_the_delta_alone_and_the_row_gains_exactly_that_bit(self):
        bar = ColumnBar(rows={6: R6, 7: R7})
        got = self.burn(bar)
        self.assertEqual(bar.programs, [(6, 1 << 27)])       # not before|delta
        self.assertEqual(got, R6 | (1 << 27))
        self.assertEqual(bar.rows[6], R6 | (1 << 27))
        self.assertEqual(bar.rows[7], R7)                    # the pair is two calls

    def test_an_already_burnt_bit_is_left_alone(self):
        bar = ColumnBar(rows={6: R6 | (1 << 27)})
        self.assertEqual(self.burn(bar), R6 | (1 << 27))
        self.assertEqual(bar.programs, [])

    def test_refuses_without_the_window_armed(self):
        bar = ColumnBar(rows={6: R6})
        with self.assertRaises(ffmacro.FuseControllerError) as cm:
            ffmacro.program_column_row(bar.rd, bar.wr, 6, 1 << 27, R6,
                                       sleep=noop, clock=zero_clock)
        self.assertIn("not armed", str(cm.exception))
        self.assertEqual(bar.programs, [])

    def test_refuses_a_multi_bit_delta(self):
        bar = ColumnBar(rows={6: R6})
        with self.assertRaises(ffmacro.FuseControllerError) as cm:
            self.burn(bar, delta=0x18040000)
        self.assertIn("not a single bit", str(cm.exception))
        self.assertEqual(bar.programs, [])

    def test_refuses_rows_the_ff_verb_owns_and_vice_versa(self):
        """The two verbs together cover the array with no overlap: the record
        writer refuses everything below the pool, the delta writer refuses
        everything above it."""
        bar = ColumnBar(rows={315: 0})
        for row in (222, 315, 487, 488, 507, 511):
            with self.assertRaises(ffmacro.FuseControllerError) as cm:
                self.burn(bar, row=row, expect=0)
            self.assertIn("outside the factory rows", str(cm.exception))
        self.assertEqual(bar.programs, [])
        ffmacro.arm(bar.rd, bar.wr)
        for row in (0, 6, 48, 221):
            with self.assertRaises(ffmacro.FuseControllerError) as cm:
                ffmacro.program_row(bar.rd, bar.wr, row, 0x1,
                                    sleep=noop, clock=zero_clock)
            self.assertIn("outside the FF pool", str(cm.exception))

    def test_refuses_the_control_and_defect_bands_even_as_one_bit(self):
        bar = ColumnBar(rows={0: 0, 1: 0, 22: 0x1000, 47: 0})
        for row, delta in ((0, 1 << 3), (1, 1 << 3), (22, 1 << 19),
                           (23, 1 << 19), (16, 1), (47, 1)):
            with self.assertRaises(ffmacro.FuseControllerError) as cm:
                self.burn(bar, row=row, delta=delta, expect=0x1000 if row in
                          (22, 23) else 0)
            self.assertIn("refusing to program column row", str(cm.exception))
        self.assertEqual(bar.programs, [])

    def test_refuses_ecc_en_control_by_name(self):
        bar = ColumnBar(rows={6: R6})
        with self.assertRaises(ffmacro.FuseControllerError) as cm:
            self.burn(bar, delta=1 << 29)
        self.assertIn("OPT_ECC_EN_CONTROL", str(cm.exception))
        self.assertIn("locks ECC off for good", str(cm.exception))
        self.assertEqual(bar.programs, [])

    def test_refuses_a_row_that_does_not_read_what_the_plan_says(self):
        """The irreversible version of "row changed since snapshot": the delta was
        derived from a value, and the card has to agree that it is the value the
        bit is being added to."""
        bar = ColumnBar(rows={6: R6 ^ 0x40})
        with self.assertRaises(ffmacro.FuseControllerError) as cm:
            self.burn(bar)
        self.assertIn("refusing to program an irreversible bit", str(cm.exception))
        self.assertEqual(bar.programs, [])

    def test_a_delta_already_in_the_planned_before_value_is_a_derivation_bug(self):
        bar = ColumnBar(rows={6: R6})
        with self.assertRaises(ffmacro.FuseControllerError) as cm:
            self.burn(bar, expect=R6 | (1 << 27))
        self.assertIn("derived wrong", str(cm.exception))
        self.assertEqual(bar.programs, [])

    def test_a_program_that_did_not_land_is_reported_as_not_retriable(self):
        bar = ColumnBar(rows={6: R6}, apply=False)
        with self.assertRaises(ffmacro.FuseControllerError) as cm:
            self.burn(bar)
        self.assertIn("verify mismatch", str(cm.exception))
        self.assertIn("not a retry", str(cm.exception))

    def test_a_fuseaddr_that_does_not_latch_stops_before_the_command(self):
        bar = ColumnBar(rows={6: R6}, latch_ok=False)
        with self.assertRaises(ffmacro.FuseControllerError) as cm:
            self.burn(bar)
        self.assertIn("did not latch", str(cm.exception))
        self.assertEqual([p for p in bar.programs], [])

    def test_a_window_that_closes_behind_the_write_is_said(self):
        """The row verified, so this is not a failed burn; it is the *next* write
        that must not be issued off a card that left the window."""
        bar = ColumnBar(rows={6: R6, 7: R7},
                        close_window={ffmacro.CRC_STATUS: 0x00})
        ffmacro.arm(bar.rd, bar.wr)
        with self.assertRaises(ffmacro.FuseControllerError) as cm:
            ffmacro.program_column_row(bar.rd, bar.wr, 6, 1 << 27, R6)
        self.assertIn("window closed after column row 6", str(cm.exception))
        self.assertEqual(bar.rows[6], R6 | (1 << 27))


class TestPlanCarriesThem(unittest.TestCase):
    """`gen --column`: the entries land in the file, with the warnings."""

    def test_a_plan_without_the_flag_never_touches_the_factory_rows(self):
        obj = plan(card(MEASURED))
        self.assertEqual(obj["column"], [])

    def test_the_column_entries_and_the_ff_records_are_separate_halves(self):
        obj = plan(card(MEASURED), column="all")
        self.assertEqual([e["group"] for e in obj["column"]],
                         ["col_fp64", "col_fp64", "col_ecc", "col_ecc",
                          "col_row_remap", "col_row_remap"])
        # Two address spaces, no row in common: the records live in the FF pool
        # (what an IFF record shadows), the writes in the factory array below it
        # (what only RIR could shadow, and its slots are full).
        self.assertTrue(all(FF_ROW_MIN <= r["row"] <= FF_ROW_MAX
                            for r in obj["burn"]))
        self.assertTrue(all(0 <= w["row"] <= columnfuses.COLUMN_ROW_MAX
                            for w in obj["column"]))
        self.assertFalse({r["row"] for r in obj["burn"]}
                         & {w["row"] for w in obj["column"]})
        res = simulate(card(MEASURED), obj)
        self.assertEqual(res["errors"], [])
        self.assertEqual(res["column"]["writes"], 6)
        self.assertEqual(res["column"]["rows_after"],
                         {6: R6 | (1 << 27) | (1 << 28),
                          7: R7 | (1 << 27) | (1 << 28),
                          48: R48 | 32, 49: R49 | 32})

    def test_an_id_plan_owes_the_column_debt_and_says_who_collects_it(self):
        """The bill for moving the id is that the host-side overrides stop; the
        FP64 and ECC parts of it are not payable by an FF record, so a plan that
        moves the id and skips the column writes has to say what it leaves behind.
        """
        plain = plan(card(MEASURED), a100=True)
        self.assertTrue(any("carries no col_fp64 / col_ecc write" in w
                            for w in plain["warnings"]), plain["warnings"][-3:])
        paid = plan(card(MEASURED), a100=True, column="fp64,ecc")
        self.assertFalse(any("carries no col_fp64" in w
                            for w in paid["warnings"]))

    def test_the_plan_says_the_precondition_and_the_judgement(self):
        obj = plan(card(MEASURED), column="ecc,row-remap")
        text = "\n".join(obj["warnings"])
        self.assertIn("InfoROM", text)
        self.assertIn("Remapped Rows", text)
        self.assertIn("no unlocker running", text)      # the judgement lines
        self.assertIn("verified on silicon", text)      # the evidence grade
        self.assertIn("cannot rehearse", text)
        self.assertIn("device-id rows last", text)      # the order it enforces

    def test_gen_prints_the_two_halves_separately_and_refuses_in_one(self):
        dump_path = write_json(os.path.join(tempfile.mkdtemp(), "c.json"),
                               card(MEASURED))
        out = os.path.join(os.path.dirname(dump_path), "p.json")
        rc, text = quiet(["gen", dump_path, "-o", out, "--column", "all"])
        self.assertEqual(rc, 0, text)
        self.assertIn("COLUMN write(s)", text)
        self.assertIn("delta 0x08000000", text)
        obj = json.load(open(out))
        self.assertEqual(len(obj["column"]), 6)
        rows = dict(MEASURED)
        rows[6] = R6 | (1 << 29)
        rows[7] = R7 | (1 << 29)
        bad_path = write_json(os.path.join(os.path.dirname(dump_path),
                                           "bad.json"), card(rows))
        gone = os.path.join(os.path.dirname(dump_path), "none.json")
        rc, text = quiet(["gen", bad_path, "-o", gone, "--column", "ecc"])
        self.assertEqual(rc, 2, text)
        self.assertIn("REFUSED", text)
        self.assertFalse(os.path.exists(gone),
                         "a refused plan must not exist on disk")

    def test_report_shows_the_three_bits_it_cannot_burn(self):
        dump_path = write_json(os.path.join(tempfile.mkdtemp(), "c.json"),
                               card(MEASURED))
        rc, text = quiet(["report", dump_path])
        self.assertEqual(rc, 0, text)
        self.assertIn("[Column fuses", text)
        self.assertIn("OPT_ROW_REMAPPER_EN", text)
        self.assertIn("ready to burn", text)

    def test_reserved_bits_are_named_with_their_reason_and_reading(self):
        """An unoffered bit is still a decision the operator has to see, so the
        report lists it as reserved with the reason and this card's value."""
        dump_path = write_json(os.path.join(tempfile.mkdtemp(), "c.json"),
                               card(MEASURED))
        rc, text = quiet(["report", dump_path])
        self.assertEqual(rc, 0, text)
        lines = text.split("\n")
        for key, rows in (("col_opengl", (6, 7)), ("col_vgpu", (22, 23)),
                          ("col_ttu", (2, 3)), ("ecc_control", (6, 7)),
                          ("opengl_control", (6, 7))):
            marked = [ln for ln in lines
                      if ln.startswith("  " + key) and "[reserved]" in ln]
            self.assertEqual(len(marked), 1, key)
            self.assertIn("[reserved]", marked[0])
            self.assertNotIn("ready", marked[0])
            for row in rows:
                self.assertIn("row%d=" % row, marked[0])
            reason = lines[lines.index(marked[0]) + 1]
            self.assertTrue(reason.strip(), "%s says why" % key)
        self.assertIn("Community/Contested", text)   # opengl's reason
        self.assertIn("*_DEFECTIVE", text)           # vgpu's reason
        self.assertIn("kill switch", text)           # bit 29's reason
        # the offered three are marked by state, never as reserved
        self.assertEqual(text.count("ready to burn"), len(columnfuses.TARGETS))
        for name in (r["name"] for r in columnfuses.RESERVED):
            self.assertFalse([ln for ln in lines if name in ln
                              and "ready" in ln], name)

    def test_a_reserved_key_is_refused_by_name_not_by_typo(self):
        for key in ("vgpu", "col_vgpu", "OPT_VGX_EN", "opengl", "ttu",
                    "opengl_control", "ecc-control", "opengl-control"):
            with self.subTest(key=key):
                with self.assertRaises(ValueError) as cm:
                    columnfuses.expand(key)
                self.assertIn("reserved", str(cm.exception))

    def test_the_cli_refuses_a_reserved_key_without_a_traceback(self):
        """`--column` is checked by argparse, so a reserved key is a one-line
        argument error before the snapshot is read: an operator typing the
        tutorial's `--column vgpu` gets the reason, not a stack trace."""
        dump_path = write_json(os.path.join(tempfile.mkdtemp(), "c.json"),
                               card(MEASURED))
        out = os.path.join(os.path.dirname(dump_path), "p.json")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                cli.main(["gen", dump_path, "-o", out, "--column", "vgpu"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("argument --column", err.getvalue())
        self.assertIn("reserved", err.getvalue())
        self.assertIn("OPT_VGX_EN", err.getvalue())
        self.assertFalse(os.path.exists(out))


class TestSimulateCatchesATamperedPlan(unittest.TestCase):
    """`sim`/`verify` are the last offline chance: after the burn, no readout on
    the card distinguishes these mistakes from an intended burn."""

    def base_plan(self):
        dump = card(MEASURED)
        return dump, plan(dump, column="all")

    def test_a_clean_plan_simulates(self):
        dump, obj = self.base_plan()
        self.assertEqual(simulate(dump, obj)["errors"], [])

    def test_a_stale_before_value_is_an_error(self):
        dump, obj = self.base_plan()
        # 0x40 is a bit this entry does not write, so before/after stay a valid
        # single-bit pair: the mistake left is that the value came from a different
        # snapshot, which is what the chain check (not the table) is for.
        obj["column"][4]["before"] ^= 1 << 6
        obj["column"][4]["after"] ^= 1 << 6
        self.assertTrue(any("planned before" in e
                            for e in simulate(dump, obj)["errors"]))

    def test_a_broken_chain_inside_one_row_is_an_error(self):
        dump, obj = self.base_plan()
        ecc = obj["column"][2]                 # the row-6 ECC write
        ecc["before"] = R6                      # as if the FP64 write never happened
        ecc["after"] = R6 | (1 << 28)
        self.assertTrue(any("planned before" in e
                            for e in simulate(dump, obj)["errors"]))

    def test_half_a_pair_is_refused(self):
        dump, obj = self.base_plan()
        obj["column"] = [e for e in obj["column"] if e["row"] != 7]
        errors = simulate(dump, obj)["errors"]
        self.assertTrue(any("asymmetric" in e for e in errors), errors)

    def test_a_delta_or_row_edited_after_gen_is_refused(self):
        dump, obj = self.base_plan()
        obj["column"][0]["delta_mask"] = 0x18000000
        obj["column"][0]["after"] = obj["column"][0]["before"] | 0x18000000
        self.assertTrue(any("single-bit" in e
                            for e in simulate(dump, obj)["errors"]))
        dump, obj = self.base_plan()
        obj["column"][0]["row"] = 22               # the VGX row, from the tutorial
        self.assertTrue(any("static denial" in e
                            for e in simulate(dump, obj)["errors"]))

    def test_a_snapshot_that_lost_the_factory_row_cannot_clear_the_plan(self):
        dump, obj = self.base_plan()
        del dump["ff_rows"][49]
        self.assertTrue(any("does not carry that" in e
                            for e in simulate(dump, obj)["errors"]))


FF_REC = {"row": 315, "record": "0x420004c1", "chain": 1, "block": 19,
          "old": "0x4290", "new": "0x4200", "fields": ["fbp_disable"]}
ID_REC = {"row": 316, "record": "0x416a0942", "chain": 2, "block": 37,
          "old": "0x0000", "new": "0x416a", "fields": ["pcie_devida"]}


class TestBurningColumnRows(unittest.TestCase):
    """The live-card path: order, resume, and what stops run before the YES."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.dump_path = write_json(os.path.join(self.tmp, "dump.json"),
                                    card(MEASURED))
        self.entries = column_entries()

    def plan_obj(self, records=(), column=None):
        return {"uuid": "GPU-test", "fingerprint": "abc", "targets": {},
                "warnings": [], "burn": [dict(r) for r in records],
                "column": (self.entries if column is None else column)}

    def burn(self, obj, bar=None, **kw):
        bar = bar or armed(ColumnBar(rows=dict(MEASURED)))
        logs = []
        rc = burntool.cmd_burn(bar.rd, bar.wr,
                               write_json(os.path.join(self.tmp, "p.json"), obj),
                               self.dump_path, log=logs.append,
                               sleep=noop, clock=zero_clock, **kw)
        return rc, "\n".join(logs), bar

    def test_the_six_writes_land_as_six_commands_of_one_bit_each(self):
        rc, text, bar = self.burn(self.plan_obj())
        self.assertEqual(rc, 0, text)
        self.assertEqual(bar.programs[-6:],
                         [(6, 1 << 27), (7, 1 << 27), (6, 1 << 28),
                          (7, 1 << 28), (48, 1 << 5), (49, 1 << 5)])
        self.assertEqual(bar.rows[6], R6 | (1 << 27) | (1 << 28))
        self.assertEqual(bar.rows[49], R49 | 32)
        self.assertIn("column row   6: burned OPT_SM_SPEED_SELECT_DP_CONTROL",
                      text)
        self.assertIn("judgement after the cold boot", text)

    def test_the_device_id_rows_come_last_when_there_is_a_column_phase(self):
        """A run stopped by an irreversible column write must leave a card that
        still answers 0x20c2, because that is the id the host-side unlocker's
        overrides are gated on. Without a column phase the plan keeps its order."""
        rc, text, bar = self.burn(self.plan_obj(records=[FF_REC, ID_REC]))
        self.assertEqual(rc, 0, text)
        rows = [row for row, _data in bar.programs]
        self.assertEqual(rows[:1], [315])
        self.assertEqual(rows[1:5], [6, 7, 6, 7])
        self.assertEqual(rows[5:], [48, 49, 316])
        self.assertIn("device-id record(s) last", text)
        rc2, _text2, bar2 = self.burn({"uuid": "GPU-test", "fingerprint": "abc",
                                       "targets": {}, "warnings": [],
                                       "burn": [dict(ID_REC), dict(FF_REC)]})
        self.assertEqual([row for row, _ in bar2.programs], [316, 315])

    def test_rows_selects_either_half_alone(self):
        obj = self.plan_obj(records=[FF_REC])
        rc, _text, bar = self.burn(obj, rows="315")
        self.assertEqual(rc, 0)
        self.assertEqual([row for row, _ in bar.programs], [315])
        self.assertEqual(bar.rows[6], R6)          # the column half deferred
        rc, text, bar = self.burn(self.plan_obj(), rows="6,7")
        self.assertEqual(rc, 0, text)
        self.assertEqual([row for row, _ in bar.programs], [6, 7, 6, 7])
        self.assertEqual(bar.rows[48], R48)        # the other pair left for later

    def test_a_selection_that_splits_a_redundancy_pair_is_refused(self):
        """`--rows 6` looks like the careful version of `--rows 6,7` and is the
        unrecoverable one: bit 27 in row 6 alone is the asymmetry the eligibility
        gate refuses to write into, and no later round can be talked out of it.
        Asking for the partner row is free -- its entry is skipped when the bit is
        already in the cells -- so there is no reason to accept this run."""
        for selection in ("6", "7", "48"):
            rc, text, bar = self.burn(self.plan_obj(), rows=selection)
            self.assertEqual(rc, 1, "%s: %s" % (selection, text))
            self.assertIn("redundancy pair is burnt whole or not at all", text)
            self.assertIn("Name the partner row", text)
            self.assertEqual(bar.programs, [], selection)

    def test_resuming_an_interrupted_run_skips_what_is_already_burnt(self):
        """Rows 6/7 already carry the FP64 bit (the first half of the plan got
        through), and the plan still has the ECC writes to do. The chain says the
        card is one step into itself, not one step off plan."""
        bar = armed(ColumnBar(rows={6: R6 | (1 << 27), 7: R7 | (1 << 27),
                                    48: R48, 49: R49}))
        rc, text, bar = self.burn(self.plan_obj(), bar)
        self.assertEqual(rc, 0, text)
        self.assertIn("already burnt", text)
        self.assertEqual([row for row, _ in bar.programs], [6, 7, 48, 49])
        self.assertEqual(bar.rows[6], R6 | (1 << 27) | (1 << 28))

    def test_a_hand_edited_plan_may_write_these_numbers_as_hex(self):
        """`record` has always accepted `"0x..."`, so the irreversible half of the
        file has to as well: the one file an operator checks by hand before typing
        YES is the worst place to meet a TypeError, and a value that is a string
        nobody coerced would also compare unequal to the row it was derived from."""
        obj = self.plan_obj()
        for w in obj["column"]:
            for field in ("delta_mask", "before", "after", "row", "bit"):
                w[field] = "0x%x" % w[field]
        rc, text, bar = self.burn(obj)
        self.assertEqual(rc, 0, text)
        self.assertEqual(bar.programs[-6:],
                         [(6, 1 << 27), (7, 1 << 27), (6, 1 << 28),
                          (7, 1 << 28), (48, 1 << 5), (49, 1 << 5)])

    def test_a_number_that_is_not_a_number_is_refused_not_crashed(self):
        obj = self.plan_obj()
        obj["column"][0]["delta_mask"] = "0x0800_0000"
        rc, text, bar = self.burn(obj)
        self.assertEqual(rc, 1, text)
        self.assertIn("REFUSED", text)
        self.assertIn("not a number", text)
        self.assertEqual(bar.programs, [])

    def test_a_row_that_somebody_else_wrote_stops_the_run(self):
        rows = dict(MEASURED)
        rows[48] = 0xdeadbee0                 # not in this plan's chain at all
        bar = armed(ColumnBar(rows=rows))
        rc, text, bar = self.burn(self.plan_obj(), bar)
        self.assertEqual(rc, 1, text)
        self.assertIn("somebody else wrote this row", text)
        self.assertEqual(bar.programs, [])

    def test_the_card_re_checks_the_guards_the_plan_was_derived_from(self):
        """A hand-edited plan naming the ECC control bit must be stopped by the
        card's own reading, not by whoever wrote the file."""
        entries = [dict(e) for e in self.entries]
        entries[2] = {"group": "col_ecc", "name": "OPT_ECC_EN", "row": 6,
                      "bit": 29, "delta_mask": 1 << 29, "before": R6,
                      "after": R6 | (1 << 29)}
        obj = self.plan_obj(column=entries)
        rc, text, bar = self.burn(obj)
        self.assertEqual(rc, 1, text)
        self.assertIn("OPT_ECC_EN_CONTROL", text)
        self.assertEqual(bar.programs, [])

    def test_a_two_bit_delta_is_refused_before_the_prompt(self):
        entries = [dict(e) for e in self.entries]
        entries[0]["delta_mask"] = 0x18000000
        entries[0]["after"] = R6 | 0x18000000
        asked = []
        rc, text, bar = self.burn(self.plan_obj(column=entries),
                                  confirm=lambda: asked.append(1) or True)
        self.assertEqual(rc, 1, text)
        self.assertIn("not the single-bit", text)
        self.assertEqual(asked, [], "refused before anybody was asked to confirm")
        self.assertEqual(bar.programs, [])

    def test_a_missing_factory_row_in_the_dump_is_refused(self):
        dump = card(MEASURED)
        del dump["ff_rows"][49]
        path = write_json(os.path.join(self.tmp, "partial.json"), dump)
        bar = armed(ColumnBar(rows=dict(MEASURED)))
        logs = []
        rc = burntool.cmd_burn(bar.rd, bar.wr,
                               write_json(os.path.join(self.tmp, "p2.json"),
                                          self.plan_obj()),
                               path, log=logs.append, sleep=noop,
                               clock=zero_clock)
        self.assertEqual(rc, 1, "\n".join(logs))
        text = "\n".join(logs)
        self.assertIn("REFUSED", text)
        self.assertIn("does not carry", text)         # simulate's and burntool's
        self.assertIn("49", text)                     # own wording, both agree
        self.assertEqual(bar.programs, [])

    def test_swiff_rehearses_the_records_and_says_it_cannot_rehearse_these(self):
        """An IFF record addresses the FF pool, not row 6: the rehearsal covers
        half the plan and has to be explicit about which half."""
        bar = armed(ColumnBar(rows=dict(MEASURED)))
        logs = []
        rc = burntool.cmd_swiff(bar.rd, bar.wr,
                                write_json(os.path.join(self.tmp, "p3.json"),
                                           self.plan_obj(records=[FF_REC])),
                                log=logs.append, sleep=noop,
                                clock=zero_clock)
        text = "\n".join(logs)
        self.assertEqual(rc, 0, text)
        self.assertIn("SW-IFF cannot rehearse them", text)
        self.assertEqual(bar.programs, [])
        self.assertEqual(bar.rows[6], R6)


if __name__ == "__main__":
    unittest.main()
