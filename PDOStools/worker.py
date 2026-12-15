"""Background parsing workers for PDOStools."""
from comppost_core.worker import FunctionWorker
from PDOStools.core import parse_cohpcar_lobster, scan_and_parse_dat_folder


class PDOSFolderWorker(FunctionWorker):
    """Parse a PDOS folder without blocking the GUI thread."""

    def __init__(self, folder_path, parent=None):
        super().__init__(
            lambda: scan_and_parse_dat_folder(
                folder_path, cancel_check=self.isInterruptionRequested),
            parent=parent,
        )


class COHPWorker(FunctionWorker):
    """Parse a LOBSTER COHPCAR/COOPCAR file without blocking the GUI thread."""

    def __init__(self, file_path, parent=None):
        super().__init__(
            lambda: parse_cohpcar_lobster(
                file_path, cancel_check=self.isInterruptionRequested),
            parent=parent,
        )
