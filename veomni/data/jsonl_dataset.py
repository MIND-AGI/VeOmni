# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import copy
import glob
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, TypedDict

from torch.utils.data import IterableDataset, get_worker_info

from ..distributed.parallel_state import get_parallel_state


class JSONLFileState(TypedDict):
    """State for reading a single jsonl file."""

    file_path: str
    position: int
    line_number: int
    block_size: int
    offset: int
    current_iter: int


class JSONLSampleState(TypedDict):
    """State for transformed samples extracted from the current json object."""

    pending_samples: List[Any]
    pending_sample_idx: int


class JSONLDatasetState(TypedDict):
    """Checkpoint state for stateful jsonl streaming dataset."""

    current_file_idx: int
    files_order: List[str]
    file_state: JSONLFileState
    sample_state: JSONLSampleState
    rng_state: object
    epoch: int
    global_worker_id: int
    total_workers: int


class BufShufSJSONLDatasetState(TypedDict):
    """Checkpoint state for buffered-shuffle jsonl streaming dataset."""

    current_file_idx: int
    files_order: List[str]
    file_state: JSONLFileState
    sample_state: JSONLSampleState
    sample_buffer: List[Any]
    sample_buffer_idx: int
    rng_state: object
    epoch: int
    global_worker_id: int
    total_workers: int


def _resolve_jsonl_files(file_pattern: str | Sequence[str]) -> List[str]:
    if isinstance(file_pattern, (str, Path)):
        files = sorted(glob.glob(str(file_pattern)))
    else:
        files = list(map(str, file_pattern))
    if not files:
        raise FileNotFoundError(f"No files matched pattern {file_pattern}")
    return files


def _get_worker_id_and_total_workers(
    *,
    split_by_node: bool,
    dp_rank: int,
    dp_size: int,
    worker: Optional[Any],
) -> tuple[int, int]:
    if split_by_node:
        dist_world_size = max(1, int(dp_size))
        dist_rank = max(0, int(dp_rank))
    else:
        try:
            import torch.distributed as dist

            dist_world_size = dist.get_world_size() if dist.is_initialized() else 1
            dist_rank = dist.get_rank() if dist.is_initialized() else 0
        except Exception:
            dist_world_size = 1
            dist_rank = 0

    dl_num_workers = worker.num_workers if worker is not None else 1
    dl_worker_id = worker.id if worker is not None else 0

    total_workers = dist_world_size * dl_num_workers
    global_worker_id = dist_rank * dl_num_workers + dl_worker_id
    return global_worker_id, total_workers


class SJSONLDataset(IterableDataset):
    """Stateful line-based jsonl dataset with exact file-seek resume.

    This dataset reads jsonl rows with byte-position checkpoints and applies a
    VeOmni transform per json object. The transformed output can be either a
    dict or list[dict].
    """

    def __init__(
        self,
        file_pattern: str | Sequence[str],
        transform: Optional[Any] = None,
        *,
        shuffle_files: bool = False,
        text_key: str = "text",
        random_seed: int = 12345,
        resume_state: Optional[JSONLDatasetState] = None,
        split_by_node: bool = True,
        dp_rank: int = 0,
        dp_size: int = 1,
    ) -> None:
        super().__init__()
        self.files = _resolve_jsonl_files(file_pattern)
        self.transform = transform
        self.shuffle_files = shuffle_files
        self.text_key = text_key
        self.random_seed = int(random_seed)
        self.resume_state = resume_state
        self.split_by_node = split_by_node
        self.dp_rank = int(dp_rank)
        self.dp_size = int(dp_size)

        self._current_state: Optional[JSONLDatasetState] = None

    def state_dict(self) -> JSONLDatasetState:
        if self._current_state is None:
            worker = get_worker_info()
            global_worker_id, total_workers = _get_worker_id_and_total_workers(
                split_by_node=self.split_by_node,
                dp_rank=self.dp_rank,
                dp_size=self.dp_size,
                worker=worker,
            )
            if len(self.files) >= total_workers:
                block_size, offset = 1, 0
            else:
                block_size, offset = total_workers, global_worker_id % total_workers

            return JSONLDatasetState(
                current_file_idx=0,
                files_order=self.files.copy(),
                file_state=JSONLFileState(
                    file_path=self.files[0] if self.files else "",
                    position=0,
                    line_number=0,
                    block_size=block_size,
                    offset=offset,
                    current_iter=0,
                ),
                sample_state=JSONLSampleState(
                    pending_samples=[],
                    pending_sample_idx=0,
                ),
                rng_state=random.Random(self.random_seed + global_worker_id).getstate(),
                epoch=0,
                global_worker_id=global_worker_id,
                total_workers=total_workers,
            )
        return copy.deepcopy(self._current_state)

    def load_state_dict(self, state: JSONLDatasetState) -> None:
        self.resume_state = state

    def _read_jsonl_lines(
        self,
        file_path: str,
        position: int,
        line_number: int,
        block_size: int,
        offset: int,
    ) -> Iterator[tuple[Dict[str, Any], int, int]]:
        with open(file_path, "r", encoding="utf-8") as f:
            f.seek(position)
            current_line = line_number

            while True:
                line = f.readline()
                if not line:
                    break

                if current_line % block_size == offset:
                    try:
                        data = json.loads(line)
                        next_position = f.tell()
                        next_line_number = current_line + 1
                        yield data, next_position, next_line_number
                    except json.JSONDecodeError:
                        pass
                current_line += 1

    def _setup_worker_context(
        self,
    ) -> tuple[List[str], random.Random, int, JSONLFileState, JSONLSampleState, int, int, int]:
        worker = get_worker_info()
        global_worker_id, total_workers = _get_worker_id_and_total_workers(
            split_by_node=self.split_by_node,
            dp_rank=self.dp_rank,
            dp_size=self.dp_size,
            worker=worker,
        )

        rng = random.Random()

        if self.resume_state is not None:
            if self.resume_state["global_worker_id"] != global_worker_id:
                raise ValueError(
                    f"Resume state worker ID mismatch: expected {global_worker_id}, got {self.resume_state['global_worker_id']}"
                )
            if self.resume_state["total_workers"] != total_workers:
                raise ValueError(
                    f"Resume state total workers mismatch: expected {total_workers}, got {self.resume_state['total_workers']}"
                )

            rng.setstate(self.resume_state["rng_state"])
            worker_files = self.resume_state["files_order"].copy()
            current_file_idx = int(self.resume_state["current_file_idx"])
            file_state = self.resume_state["file_state"].copy()
            sample_state = self.resume_state["sample_state"].copy()
            epoch = int(self.resume_state["epoch"])
            return (
                worker_files,
                rng,
                current_file_idx,
                file_state,
                sample_state,
                epoch,
                global_worker_id,
                total_workers,
            )

        if len(self.files) >= total_workers:
            worker_files = self.files[global_worker_id::total_workers].copy()
            block_size = 1
            offset = 0
        else:
            worker_files = self.files.copy()
            block_size = total_workers
            offset = global_worker_id % total_workers

        rng.seed(self.random_seed + global_worker_id)
        if self.shuffle_files:
            rng.shuffle(worker_files)

        file_state = JSONLFileState(
            file_path=worker_files[0] if worker_files else "",
            position=0,
            line_number=0,
            block_size=block_size,
            offset=offset,
            current_iter=0,
        )
        sample_state = JSONLSampleState(pending_samples=[], pending_sample_idx=0)

        return worker_files, rng, 0, file_state, sample_state, 0, global_worker_id, total_workers

    def _extract_samples(self, json_obj: Dict[str, Any]) -> List[Any]:
        payload = json_obj
        if self.transform is not None:
            payload = self.transform(json_obj)

        if isinstance(payload, list):
            return payload
        return [payload]

    def _update_state(
        self,
        *,
        current_file_idx: int,
        files_order: List[str],
        file_state: JSONLFileState,
        sample_state: JSONLSampleState,
        rng: random.Random,
        epoch: int,
        global_worker_id: int,
        total_workers: int,
    ) -> None:
        self._current_state = JSONLDatasetState(
            current_file_idx=current_file_idx,
            files_order=files_order.copy(),
            file_state=file_state.copy(),
            sample_state=JSONLSampleState(
                pending_samples=copy.deepcopy(sample_state["pending_samples"]),
                pending_sample_idx=int(sample_state["pending_sample_idx"]),
            ),
            rng_state=rng.getstate(),
            epoch=epoch,
            global_worker_id=global_worker_id,
            total_workers=total_workers,
        )

    def __iter__(self) -> Iterator[Any]:
        (
            worker_files,
            rng,
            current_file_idx,
            file_state,
            sample_state,
            epoch,
            global_worker_id,
            total_workers,
        ) = self._setup_worker_context()

        while True:
            for file_idx in range(current_file_idx, len(worker_files)):
                file_path = worker_files[file_idx]
                if file_idx != current_file_idx or file_state["file_path"] != file_path:
                    file_state = JSONLFileState(
                        file_path=file_path,
                        position=0,
                        line_number=0,
                        block_size=file_state["block_size"],
                        offset=file_state["offset"],
                        current_iter=file_state["current_iter"],
                    )
                    sample_state = JSONLSampleState(pending_samples=[], pending_sample_idx=0)

                # Drain pending transformed samples first.
                while sample_state["pending_sample_idx"] < len(sample_state["pending_samples"]):
                    idx = sample_state["pending_sample_idx"]
                    sample = sample_state["pending_samples"][idx]
                    sample_state["pending_sample_idx"] += 1
                    self._update_state(
                        current_file_idx=file_idx,
                        files_order=worker_files,
                        file_state=file_state,
                        sample_state=sample_state,
                        rng=rng,
                        epoch=epoch,
                        global_worker_id=global_worker_id,
                        total_workers=total_workers,
                    )
                    yield sample

                sample_state = JSONLSampleState(pending_samples=[], pending_sample_idx=0)

                for json_obj, next_position, next_line_number in self._read_jsonl_lines(
                    file_path=file_state["file_path"],
                    position=file_state["position"],
                    line_number=file_state["line_number"],
                    block_size=file_state["block_size"],
                    offset=file_state["offset"],
                ):
                    if self.text_key in json_obj or "content" in json_obj or self.transform is not None:
                        line_samples = self._extract_samples(json_obj)
                    else:
                        continue

                    file_state = JSONLFileState(
                        file_path=file_state["file_path"],
                        position=next_position,
                        line_number=next_line_number,
                        block_size=file_state["block_size"],
                        offset=file_state["offset"],
                        current_iter=file_state["current_iter"],
                    )
                    sample_state = JSONLSampleState(
                        pending_samples=line_samples,
                        pending_sample_idx=0,
                    )

                    while sample_state["pending_sample_idx"] < len(sample_state["pending_samples"]):
                        idx = sample_state["pending_sample_idx"]
                        sample = sample_state["pending_samples"][idx]
                        sample_state["pending_sample_idx"] += 1
                        self._update_state(
                            current_file_idx=file_idx,
                            files_order=worker_files,
                            file_state=file_state,
                            sample_state=sample_state,
                            rng=rng,
                            epoch=epoch,
                            global_worker_id=global_worker_id,
                            total_workers=total_workers,
                        )
                        yield sample

                    sample_state = JSONLSampleState(pending_samples=[], pending_sample_idx=0)

                self._update_state(
                    current_file_idx=file_idx,
                    files_order=worker_files,
                    file_state=file_state,
                    sample_state=sample_state,
                    rng=rng,
                    epoch=epoch,
                    global_worker_id=global_worker_id,
                    total_workers=total_workers,
                )

            epoch += 1
            current_file_idx = 0
            if self.shuffle_files:
                rng.shuffle(worker_files)

            file_state = JSONLFileState(
                file_path=worker_files[0],
                position=0,
                line_number=0,
                block_size=file_state["block_size"],
                offset=file_state["offset"],
                current_iter=file_state["current_iter"] + 1,
            )
            sample_state = JSONLSampleState(pending_samples=[], pending_sample_idx=0)

    def __len__(self) -> int:
        raise NotImplementedError("__len__ is not implemented for SJSONLDataset")

    def __getitem__(self, index: int):
        raise NotImplementedError("__getitem__ is not implemented for SJSONLDataset")


class BufShufSJSONLDataset(IterableDataset):
    """Stateful jsonl dataset with sample-level buffered shuffling."""

    def __init__(
        self,
        file_pattern: str | Sequence[str],
        transform: Optional[Any] = None,
        *,
        shuffle_files: bool = False,
        text_key: str = "text",
        random_seed: int = 12345,
        resume_state: Optional[BufShufSJSONLDatasetState] = None,
        sample_buffer_size: int = 1000,
        split_by_node: bool = True,
        dp_rank: int = 0,
        dp_size: int = 1,
    ) -> None:
        super().__init__()
        self.files = _resolve_jsonl_files(file_pattern)
        self.transform = transform
        self.shuffle_files = shuffle_files
        self.text_key = text_key
        self.random_seed = int(random_seed)
        self.resume_state = resume_state
        self.sample_buffer_size = int(sample_buffer_size)
        self.split_by_node = split_by_node
        self.dp_rank = int(dp_rank)
        self.dp_size = int(dp_size)

        self._current_state: Optional[BufShufSJSONLDatasetState] = None

    def state_dict(self) -> BufShufSJSONLDatasetState:
        if self._current_state is None:
            worker = get_worker_info()
            global_worker_id, total_workers = _get_worker_id_and_total_workers(
                split_by_node=self.split_by_node,
                dp_rank=self.dp_rank,
                dp_size=self.dp_size,
                worker=worker,
            )
            if len(self.files) >= total_workers:
                block_size, offset = 1, 0
            else:
                block_size, offset = total_workers, global_worker_id % total_workers

            return BufShufSJSONLDatasetState(
                current_file_idx=0,
                files_order=self.files.copy(),
                file_state=JSONLFileState(
                    file_path=self.files[0] if self.files else "",
                    position=0,
                    line_number=0,
                    block_size=block_size,
                    offset=offset,
                    current_iter=0,
                ),
                sample_state=JSONLSampleState(
                    pending_samples=[],
                    pending_sample_idx=0,
                ),
                sample_buffer=[],
                sample_buffer_idx=0,
                rng_state=random.Random(self.random_seed + global_worker_id).getstate(),
                epoch=0,
                global_worker_id=global_worker_id,
                total_workers=total_workers,
            )
        return copy.deepcopy(self._current_state)

    def load_state_dict(self, state: BufShufSJSONLDatasetState) -> None:
        self.resume_state = state

    def _read_jsonl_lines(
        self,
        file_path: str,
        position: int,
        line_number: int,
        block_size: int,
        offset: int,
    ) -> Iterator[tuple[Dict[str, Any], int, int]]:
        with open(file_path, "r", encoding="utf-8") as f:
            f.seek(position)
            current_line = line_number

            while True:
                line = f.readline()
                if not line:
                    break

                if current_line % block_size == offset:
                    try:
                        data = json.loads(line)
                        next_position = f.tell()
                        next_line_number = current_line + 1
                        yield data, next_position, next_line_number
                    except json.JSONDecodeError:
                        pass
                current_line += 1

    def _extract_samples(self, json_obj: Dict[str, Any]) -> List[Any]:
        payload = json_obj
        if self.transform is not None:
            payload = self.transform(json_obj)

        if isinstance(payload, list):
            return payload
        return [payload]

    def _setup_worker_context(
        self,
    ) -> tuple[List[str], random.Random, int, JSONLFileState, JSONLSampleState, List[Any], int, int, int, int]:
        worker = get_worker_info()
        global_worker_id, total_workers = _get_worker_id_and_total_workers(
            split_by_node=self.split_by_node,
            dp_rank=self.dp_rank,
            dp_size=self.dp_size,
            worker=worker,
        )

        rng = random.Random()

        if self.resume_state is not None:
            if self.resume_state["global_worker_id"] != global_worker_id:
                raise ValueError(
                    f"Resume state worker ID mismatch: expected {global_worker_id}, got {self.resume_state['global_worker_id']}"
                )
            if self.resume_state["total_workers"] != total_workers:
                raise ValueError(
                    f"Resume state total workers mismatch: expected {total_workers}, got {self.resume_state['total_workers']}"
                )

            rng.setstate(self.resume_state["rng_state"])
            return (
                self.resume_state["files_order"].copy(),
                rng,
                int(self.resume_state["current_file_idx"]),
                self.resume_state["file_state"].copy(),
                self.resume_state["sample_state"].copy(),
                copy.deepcopy(self.resume_state["sample_buffer"]),
                int(self.resume_state["sample_buffer_idx"]),
                int(self.resume_state["epoch"]),
                global_worker_id,
                total_workers,
            )

        if len(self.files) >= total_workers:
            worker_files = self.files[global_worker_id::total_workers].copy()
            block_size = 1
            offset = 0
        else:
            worker_files = self.files.copy()
            block_size = total_workers
            offset = global_worker_id % total_workers

        rng.seed(self.random_seed + global_worker_id)
        if self.shuffle_files:
            rng.shuffle(worker_files)

        file_state = JSONLFileState(
            file_path=worker_files[0] if worker_files else "",
            position=0,
            line_number=0,
            block_size=block_size,
            offset=offset,
            current_iter=0,
        )

        return (
            worker_files,
            rng,
            0,
            file_state,
            JSONLSampleState(pending_samples=[], pending_sample_idx=0),
            [],
            0,
            0,
            global_worker_id,
            total_workers,
        )

    def _update_state(
        self,
        *,
        current_file_idx: int,
        files_order: List[str],
        file_state: JSONLFileState,
        sample_state: JSONLSampleState,
        sample_buffer: List[Any],
        sample_buffer_idx: int,
        rng: random.Random,
        epoch: int,
        global_worker_id: int,
        total_workers: int,
    ) -> None:
        self._current_state = BufShufSJSONLDatasetState(
            current_file_idx=current_file_idx,
            files_order=files_order.copy(),
            file_state=file_state.copy(),
            sample_state=JSONLSampleState(
                pending_samples=copy.deepcopy(sample_state["pending_samples"]),
                pending_sample_idx=int(sample_state["pending_sample_idx"]),
            ),
            sample_buffer=copy.deepcopy(sample_buffer),
            sample_buffer_idx=int(sample_buffer_idx),
            rng_state=rng.getstate(),
            epoch=epoch,
            global_worker_id=global_worker_id,
            total_workers=total_workers,
        )

    def __iter__(self) -> Iterator[Any]:
        (
            worker_files,
            rng,
            current_file_idx,
            file_state,
            sample_state,
            sample_buffer,
            sample_buffer_idx,
            epoch,
            global_worker_id,
            total_workers,
        ) = self._setup_worker_context()

        while True:
            for file_idx in range(current_file_idx, len(worker_files)):
                file_path = worker_files[file_idx]
                if file_idx != current_file_idx or file_state["file_path"] != file_path:
                    file_state = JSONLFileState(
                        file_path=file_path,
                        position=0,
                        line_number=0,
                        block_size=file_state["block_size"],
                        offset=file_state["offset"],
                        current_iter=file_state["current_iter"],
                    )
                    sample_state = JSONLSampleState(pending_samples=[], pending_sample_idx=0)

                # Drain checkpointed sample buffer first.
                while sample_buffer_idx < len(sample_buffer):
                    sample = sample_buffer[sample_buffer_idx]
                    sample_buffer_idx += 1
                    self._update_state(
                        current_file_idx=file_idx,
                        files_order=worker_files,
                        file_state=file_state,
                        sample_state=sample_state,
                        sample_buffer=sample_buffer,
                        sample_buffer_idx=sample_buffer_idx,
                        rng=rng,
                        epoch=epoch,
                        global_worker_id=global_worker_id,
                        total_workers=total_workers,
                    )
                    yield sample

                sample_buffer = []
                sample_buffer_idx = 0

                # Drain pending transformed samples first.
                while sample_state["pending_sample_idx"] < len(sample_state["pending_samples"]):
                    sample_buffer.append(sample_state["pending_samples"][sample_state["pending_sample_idx"]])
                    sample_state["pending_sample_idx"] += 1

                sample_state = JSONLSampleState(pending_samples=[], pending_sample_idx=0)

                for json_obj, next_position, next_line_number in self._read_jsonl_lines(
                    file_path=file_state["file_path"],
                    position=file_state["position"],
                    line_number=file_state["line_number"],
                    block_size=file_state["block_size"],
                    offset=file_state["offset"],
                ):
                    if self.text_key in json_obj or "content" in json_obj or self.transform is not None:
                        line_samples = self._extract_samples(json_obj)
                    else:
                        continue

                    file_state = JSONLFileState(
                        file_path=file_state["file_path"],
                        position=next_position,
                        line_number=next_line_number,
                        block_size=file_state["block_size"],
                        offset=file_state["offset"],
                        current_iter=file_state["current_iter"],
                    )

                    sample_state = JSONLSampleState(
                        pending_samples=line_samples,
                        pending_sample_idx=0,
                    )
                    while sample_state["pending_sample_idx"] < len(sample_state["pending_samples"]):
                        sample_buffer.append(sample_state["pending_samples"][sample_state["pending_sample_idx"]])
                        sample_state["pending_sample_idx"] += 1

                    sample_state = JSONLSampleState(pending_samples=[], pending_sample_idx=0)

                    if len(sample_buffer) >= self.sample_buffer_size:
                        rng.shuffle(sample_buffer)
                        sample_buffer_idx = 0
                        while sample_buffer_idx < len(sample_buffer):
                            sample = sample_buffer[sample_buffer_idx]
                            sample_buffer_idx += 1
                            self._update_state(
                                current_file_idx=file_idx,
                                files_order=worker_files,
                                file_state=file_state,
                                sample_state=sample_state,
                                sample_buffer=sample_buffer,
                                sample_buffer_idx=sample_buffer_idx,
                                rng=rng,
                                epoch=epoch,
                                global_worker_id=global_worker_id,
                                total_workers=total_workers,
                            )
                            yield sample
                        sample_buffer = []
                        sample_buffer_idx = 0

                if sample_buffer:
                    rng.shuffle(sample_buffer)
                    sample_buffer_idx = 0
                    while sample_buffer_idx < len(sample_buffer):
                        sample = sample_buffer[sample_buffer_idx]
                        sample_buffer_idx += 1
                        self._update_state(
                            current_file_idx=file_idx,
                            files_order=worker_files,
                            file_state=file_state,
                            sample_state=sample_state,
                            sample_buffer=sample_buffer,
                            sample_buffer_idx=sample_buffer_idx,
                            rng=rng,
                            epoch=epoch,
                            global_worker_id=global_worker_id,
                            total_workers=total_workers,
                        )
                        yield sample

                sample_buffer = []
                sample_buffer_idx = 0
                self._update_state(
                    current_file_idx=file_idx,
                    files_order=worker_files,
                    file_state=file_state,
                    sample_state=sample_state,
                    sample_buffer=sample_buffer,
                    sample_buffer_idx=sample_buffer_idx,
                    rng=rng,
                    epoch=epoch,
                    global_worker_id=global_worker_id,
                    total_workers=total_workers,
                )

            epoch += 1
            current_file_idx = 0
            if self.shuffle_files:
                rng.shuffle(worker_files)

            file_state = JSONLFileState(
                file_path=worker_files[0],
                position=0,
                line_number=0,
                block_size=file_state["block_size"],
                offset=file_state["offset"],
                current_iter=file_state["current_iter"] + 1,
            )
            sample_state = JSONLSampleState(pending_samples=[], pending_sample_idx=0)
            sample_buffer = []
            sample_buffer_idx = 0

    def __len__(self) -> int:
        raise NotImplementedError("__len__ is not implemented for BufShufSJSONLDataset")

    def __getitem__(self, index: int):
        raise NotImplementedError("__getitem__ is not implemented for BufShufSJSONLDataset")


def build_stateful_jsonl_dataset(
    train_path: str,
    transform: Optional[Any],
    seed: int,
    shuffle: bool,
    split_by_node: bool,
    text_key: str,
) -> SJSONLDataset:
    parallel_state = get_parallel_state()
    return SJSONLDataset(
        file_pattern=train_path,
        transform=transform,
        shuffle_files=shuffle,
        text_key=text_key,
        random_seed=seed,
        split_by_node=split_by_node,
        dp_rank=int(getattr(parallel_state, "dp_rank", 0)),
        dp_size=int(getattr(parallel_state, "dp_size", 1)),
    )


def build_bufshuf_stateful_jsonl_dataset(
    train_path: str,
    transform: Optional[Any],
    seed: int,
    shuffle: bool,
    split_by_node: bool,
    text_key: str,
    sample_buffer_size: int,
) -> BufShufSJSONLDataset:
    parallel_state = get_parallel_state()
    return BufShufSJSONLDataset(
        file_pattern=train_path,
        transform=transform,
        shuffle_files=shuffle,
        text_key=text_key,
        random_seed=seed,
        sample_buffer_size=sample_buffer_size,
        split_by_node=split_by_node,
        dp_rank=int(getattr(parallel_state, "dp_rank", 0)),
        dp_size=int(getattr(parallel_state, "dp_size", 1)),
    )
