# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""Acquisition panel: empty; task buttons are added here as tasks are rebuilt."""

from PyQt6.QtWidgets import QWidget, QVBoxLayout

from minimiao import logger


class AcqPanel(QWidget):

    def __init__(self, logg=None, parent=None):
        super().__init__(parent)
        self.logg = logg or logger.setup_logging()
        self.layout_main = QVBoxLayout(self)
        self.layout_main.addStretch(1)
        self.setLayout(self.layout_main)
