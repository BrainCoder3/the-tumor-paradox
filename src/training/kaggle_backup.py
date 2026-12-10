"""Publish existing verified checkpoint snapshots to private Kaggle dataset versions."""

import hashlib
import os
import re
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from .artifacts import PersistenceError, _read_head
from .colab_backup import CheckpointBackups, _identity, _verify_file

_PAYLOAD = "snapshot.bundle"
_HEADER = b"TUMOR_SNAPSHOT_1"


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class PrivateKaggleDatasets:
    """Use the signed-in Kaggle runtime and check destination privacy before every transfer."""

    def __init__(self, owner: str, prefix: str, free_bytes: int):
        if not re.fullmatch(r"[a-z0-9-]{2,30}", owner) or not re.fullmatch(r"[a-z0-9-]{2,20}", prefix):
            raise ValueError("Provide the Kaggle username and a dedicated private dataset prefix.")
        if type(free_bytes) is not int or free_bytes <= 0:
            raise ValueError("Supply the remaining private dataset quota in bytes from Kaggle account settings.")
        self.owner = owner
        self.prefix = prefix
        self.free_bytes = free_bytes
        self._inventory = {}
        self._inventory_expiry = 0.0

    @staticmethod
    def _read_api(call):
        from requests import HTTPError

        for attempt in range(5):
            try:
                return call()
            except HTTPError as error:
                response = error.response
                if response is None or response.status_code != 429 or attempt == 4:
                    raise
                delay = response.headers.get("Retry-After", "")
                sleep(int(delay) if delay.isdecimal() else 10 * 2**attempt)

    def _owned_datasets(self, api):
        from kagglesdk.datasets.types.dataset_api_service import ApiListDatasetsRequest, DatasetSelectionGroup

        if monotonic() < self._inventory_expiry:
            return self._inventory
        rows = {}
        page = None
        while True:
            def list_page():
                query = ApiListDatasetsRequest()
                query.group = DatasetSelectionGroup.DATASET_SELECTION_GROUP_MY
                query.page_token = page
                return api.list_datasets(query)

            result = self._read_api(list_page)
            rows.update((row.ref, row) for row in result.datasets)
            page = result.next_page_token
            if not page:
                break
        self._inventory = rows
        self._inventory_expiry = monotonic() + 120
        return rows

    def version(self, slug, *, force=False):
        from kagglehub.clients import build_kaggle_client
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
        from requests import HTTPError

        handle = f"{self.owner}/{slug}"
        with build_kaggle_client() as client:
            api = client.datasets.dataset_api_client
            if not force and handle not in self._owned_datasets(api):
                return None
            try:
                def get():
                    request = ApiGetDatasetRequest()
                    request.owner_slug = self.owner
                    request.dataset_slug = slug
                    return api.get_dataset(request)

                dataset = self._read_api(get)
            except HTTPError as error:
                if error.response is None or error.response.status_code not in (403, 404):
                    raise
                # Kaggle hides unknown names behind 403. Check the signed-in
                # account's inventory rather than treating denial as absence.
                dataset = self._owned_datasets(api).get(handle)
                if dataset is None:
                    return None
            if not dataset.is_private:
                raise PersistenceError(f"Kaggle dataset {handle} must be private.")
            self._inventory[handle] = dataset
            return dataset.current_version_number

    def download(self, slug, version, name):
        import kagglehub

        return Path(kagglehub.dataset_download(f"{self.owner}/{slug}/versions/{version}", path=name))

    def publish(self, slug, payload, notes):
        import kagglehub
        from kagglehub.clients import BackendError
        from requests import HTTPError

        previous = self.version(slug, force=True)
        if previous == 0:
            raise PersistenceError(f"Kaggle is still processing the first version of {slug}. Rerun after it is ready.")
        if payload.stat().st_size > self.free_bytes:
            raise PersistenceError("Kaggle private dataset quota is below the size of the pending backup.")
        digest = _sha256(payload)
        if previous is not None and _sha256(self.download(slug, previous, payload.name)) == digest:
            return previous
        self.free_bytes -= payload.stat().st_size
        kagglehub.dataset_upload(f"{self.owner}/{slug}", str(payload.parent), version_notes=notes)
        deadline = monotonic() + 300
        while monotonic() < deadline:
            current = self.version(slug, force=True)
            if current and current > (previous or 0):
                if current != (previous or 0) + 1:
                    raise PersistenceError("Kaggle dataset advanced concurrently. Verify the newest version before retrying.")
                try:
                    downloaded = self.download(slug, current, payload.name)
                except (BackendError, HTTPError, FileNotFoundError):
                    sleep(5)
                    continue
                if _sha256(downloaded) != digest:
                    raise PersistenceError("Kaggle backup readback SHA-256 differs from the uploaded file.")
                return current
            sleep(5)
        raise PersistenceError("Kaggle backup was submitted but readback timed out. Resume only after verification.")


class KaggleCheckpointBackups(CheckpointBackups):
    """Reuse the checkpoint registry and compact receipts with a private version per verified boundary."""

    def __init__(self, root: Path, storage: PrivateKaggleDatasets):
        super().__init__(root, compact=True)
        self.storage = storage
        self._verified = {}

    def _slug(self, identity):
        _, experiment, attempt = identity
        name = f"{self.storage.prefix}-{experiment}-{attempt}".lower().replace("_", "-")
        return name

    def latest(self, relative_attempt):
        if relative_attempt.is_absolute() or len(relative_attempt.parts) != 3 or ".." in relative_attempt.parts:
            raise ValueError("Provide a relative stage, experiment and attempt identity.")
        attempt = self.root / relative_attempt
        identity = _identity(attempt)
        slug = self._slug(identity)
        local = super().latest(relative_attempt)
        version = self.storage.version(slug)
        if version is None:
            return local
        if not version:
            raise PersistenceError(f"Kaggle backup {slug} is still being processed.")
        if local is not None and self._verified.get(identity) == (version, local[2][-1]):
            return local
        bundle = self.storage.download(slug, version, _PAYLOAD)
        with TemporaryDirectory(prefix=".kaggle-restore-", dir=self.root) as temp:
            staging = Path(temp)
            with bundle.open("rb") as stream:
                if stream.read(len(_HEADER)) != _HEADER:
                    raise PersistenceError("Kaggle backup file has an invalid header.")
                with tarfile.open(fileobj=stream, mode="r|") as archive:
                    for member in archive:
                        parts = Path(member.name).parts
                        if (not member.isfile() or len(parts) != 2 or ".." in parts
                                or not re.fullmatch(r"(?:objects|epoch-[0-9]+-[a-f0-9]{32}-[a-z0-9_]+)", parts[0])
                                or not re.fullmatch(r"(?:[a-f0-9]{64}|commit\.json|verified-backup\.json)", parts[1])):
                            raise PersistenceError("Kaggle archive contains an unexpected entry.")
                        target = staging.joinpath(*identity, *parts)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.extractfile(member) as original, target.open("xb") as output:
                            shutil.copyfileobj(original, output)
            received = CheckpointBackups(staging, compact=True).latest(Path(*identity))
            if received is None or received[1]["schema"] != 2:
                raise PersistenceError("Kaggle archive does not contain a verified compact checkpoint.")
            snapshot, receipt, chain = received
            if (local is not None and local[2] != chain[:len(local[2])]):
                raise PersistenceError("Local and Kaggle backup histories disagree.")
            self._install(attempt, snapshot, receipt)
            self._verified[identity] = (version, chain[-1])
        return super().latest(relative_attempt)

    def _install(self, attempt, snapshot, receipt):
        objects = attempt / "objects"
        objects.mkdir(parents=True, exist_ok=True)
        for name, record in receipt["files"].items():
            if name == "commit.json":
                continue
            digest = record["sha256"]
            target = objects / digest
            if not target.exists():
                os.replace(snapshot.parent / "objects" / digest, target)
            _verify_file(target, record)
        destination = attempt / snapshot.name
        if destination.exists():
            if self.inspect(destination) != receipt:
                raise PersistenceError("Conflicting Kaggle backup receipt.")
        else:
            os.replace(snapshot, destination)
        return destination

    def publish(self, attempt, expected):
        identity = _identity(attempt)
        slug = self._slug(identity)
        latest = self.latest(Path(*identity))
        if latest is not None:
            _, local_chain = _read_head(attempt)
            if latest[2] != tuple(local_chain[:len(latest[2])]):
                raise PersistenceError("Refusing to overwrite an unrelated Kaggle checkpoint history.")
            if latest[2][-1] == expected and identity in self._verified:
                return latest[0]
        with TemporaryDirectory(prefix=".kaggle-publish-", dir=self.root) as temp:
            stage = Path(temp)
            staging = stage / "checkpoint"
            staging.mkdir()
            staged = CheckpointBackups(staging, compact=True)
            snapshot = staged.publish(attempt, expected)
            receipt = staged.inspect(snapshot)
            upload = stage / "upload"
            upload.mkdir()
            payload = upload / _PAYLOAD
            with payload.open("xb") as stream:
                stream.write(_HEADER)
                with tarfile.open(fileobj=stream, mode="w|") as archive:
                    for name in ("commit.json", "verified-backup.json"):
                        archive.add(snapshot / name, arcname=f"{snapshot.name}/{name}")
                    digests = {record["sha256"] for name, record in receipt["files"].items() if name != "commit.json"}
                    for digest in sorted(digests):
                        archive.add(snapshot.parent / "objects" / digest, arcname=f"objects/{digest}")
            version = self.storage.publish(slug, payload, f"Verified epoch {expected.epoch} {expected.sha256}")
            destination = self._install(self.root.joinpath(*identity), snapshot, receipt)
        self._verified[identity] = (version, expected)
        return destination
