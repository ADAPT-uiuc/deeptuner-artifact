"""Identity program selector: collected programs (the DB says which, the corpus tree what), or a replayed round's."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import ProgramSelector
from ..sample_info import SampleInfo
from ..spaces import (
    PROGRAM_META_FILE_NAME,
    Program,
    read_program_meta,
    short,
)
from ...utils.execution_db import get_global_db


class IdentityProgramSelector(ProgramSelector):

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.log = logging.getLogger("identity_program_selector")

    def select(self, info: SampleInfo) -> List[Program]:
        db = get_global_db()
        if info.replay_run_id is not None:
            hashes = self._replay_hashes(db, info)
        else:
            records = db.get_system_data(system=info.system, success_only=True)
            hashes = list(dict.fromkeys(r['program'] for r in records))

        root = Path(info.corpus_root)
        programs: List[Program] = []
        num_excluded = 0
        for program_hash in hashes:
            if info.replay_run_id is None and len(programs) >= info.num_programs:
                break
            if program_hash in info.excluded:
                num_excluded += 1
                continue
            program = self._read_program(root / f"batch_{program_hash}",
                                         program_hash)
            if program is None:
                continue
            programs.append(program)

        if num_excluded:
            self.log.info(
                "identity_program_selector: skipped %d pruned pipeline(s) of "
                "%d known to the DB", num_excluded, len(hashes),
            )
        if info.replay_run_id is not None:
            if len(programs) != info.num_programs:
                self.log.info(
                    "identity_program_selector: replaying run %s epoch %d "
                    "(corpus %r) gives %d program(s); num_programs is set to "
                    "%d and is ignored under replay",
                    info.replay_run_id, info.data_epoch, info.corpus,
                    len(programs), info.num_programs,
                )
            if len(programs) < len(hashes) - num_excluded:
                self.log.warning(
                    "identity_program_selector: run %s epoch %d recorded %d "
                    "program(s) but only %d could be read from %s — the corpus "
                    "tree does not match the run being replayed",
                    info.replay_run_id, info.data_epoch, len(hashes),
                    len(programs), root,
                )
        elif len(programs) < info.num_programs:
            self.log.warning(
                "identity_program_selector: asked for %d programs, found %d "
                "in %s (%d of the %d in the DB were pruned; otherwise nothing "
                "collected yet, or the DB and the corpus tree have diverged)",
                info.num_programs, len(programs), root, num_excluded, len(hashes),
            )
        return programs

    def _replay_hashes(self, db, info: SampleInfo) -> List[str]:
        """The distinct programs one round of the replayed run collected, in the order the ledger recorded them."""
        pairs = db.get_epoch_membership(
            run_id=info.replay_run_id,
            system=info.system,
            epoch=info.data_epoch,
            corpus=info.corpus,
        )
        hashes = list(dict.fromkeys(program for program, _ in pairs))
        if not hashes:
            self.log.warning(
                "identity_program_selector: run %s recorded no programs for "
                "epoch %d of corpus %r; this round collects nothing",
                info.replay_run_id, info.data_epoch, info.corpus,
            )
        return hashes

    def _read_program(self, batch_dir: Path,
                      program_hash: str) -> Optional[Program]:
        """Rebuild a batch dir's Program from its choice stream and program_meta.json; None unless the hash matches."""
        for sample_path in sorted(batch_dir.glob("sample_*")):
            choices_file = sample_path / "rng_choices.txt"
            try:
                config = [int(tok) for tok in choices_file.read_text().split()]
            except (OSError, ValueError) as e:
                self.log.debug("unreadable choices file %s: %s", choices_file, e)
                continue

            meta = read_program_meta(sample_path)
            if meta is None:
                self.log.debug("no readable %s in %s",
                               PROGRAM_META_FILE_NAME, sample_path)
                continue

            try:
                program = Program(config=config,
                                  seed=int(meta["seed"]),
                                  max_stages=int(meta["max_stages"]))
            except (KeyError, TypeError, ValueError) as e:
                self.log.debug("malformed %s in %s: %s",
                               PROGRAM_META_FILE_NAME, sample_path, e)
                continue

            if short(program.hash) != program_hash:
                self.log.warning(
                    "identity_program_selector: batch_%s rebuilds to program "
                    "%s; the corpus was written by a different serialization "
                    "or hashing than this run uses. Skipping it.",
                    program_hash, short(program.hash),
                )
                return None
            return program

        self.log.debug(
            "identity_program_selector: no sample dir under %s carries both "
            "rng_choices.txt and %s; cannot replay this program",
            batch_dir, PROGRAM_META_FILE_NAME,
        )
        return None
