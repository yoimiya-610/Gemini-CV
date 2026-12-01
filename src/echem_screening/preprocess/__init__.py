"""Scan segmentation and signal primitives shared by electrochemical analyses."""

from .scans import ScanBranch, ScanDirection, ScanSplitConfig, split_scan_branches

__all__ = ["ScanBranch", "ScanDirection", "ScanSplitConfig", "split_scan_branches"]
