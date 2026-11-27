"""
ui/dialogs/custom_function_dialog.py
Dialog for creating, editing, and permanently registering custom analysis metrics.
Provides a code template integrating with both the Visualisation Screen and the
Parameters Sidebar, complete with syntax highlighting, indentation, and live validation.
"""

import re
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QPlainTextEdit, QPushButton, QFrame,
    QWidget, QMessageBox, QTextEdit
)
from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QFont, QColor, QTextCharFormat, QSyntaxHighlighter
)

from core import custom_metrics_manager


class PythonSyntaxHighlighter(QSyntaxHighlighter):
    """Accurate syntax highlighter for Python code with distinct colors."""

    def __init__(self, parent=None):
        super().__init__(parent)

        # 1. Keywords (Royal Blue, Bold)
        self._kw_format = QTextCharFormat()
        self._kw_format.setForeground(QColor("#2563EB"))
        self._kw_format.setFontWeight(QFont.Bold)

        # 2. Builtins (Purple, Bold)
        self._builtin_format = QTextCharFormat()
        self._builtin_format.setForeground(QColor("#7C3AED"))
        self._builtin_format.setFontWeight(QFont.Bold)

        # 3. Function names after 'def' (Cyan / Teal, Bold)
        self._func_format = QTextCharFormat()
        self._func_format.setForeground(QColor("#0891B2"))
        self._func_format.setFontWeight(QFont.Bold)

        # 4. Numbers (Amber / Orange)
        self._num_format = QTextCharFormat()
        self._num_format.setForeground(QColor("#D97706"))

        # 5. Single-line Strings (Emerald Green)
        self._string_format = QTextCharFormat()
        self._string_format.setForeground(QColor("#059669"))

        # 6. Multi-line Docstrings (Forest Green, Italic)
        self._docstring_format = QTextCharFormat()
        self._docstring_format.setForeground(QColor("#047857"))
        self._docstring_format.setFontItalic(True)

        # 7. Comments (Slate Gray, Italic)
        self._comment_format = QTextCharFormat()
        self._comment_format.setForeground(QColor("#64748B"))
        self._comment_format.setFontItalic(True)

        # Regex patterns
        keywords = [
            "and", "as", "assert", "break", "class", "continue", "def",
            "del", "elif", "else", "except", "False", "finally", "for",
            "from", "global", "if", "import", "in", "is", "lambda", "None",
            "nonlocal", "not", "or", "pass", "raise", "return", "True",
            "try", "while", "with", "yield"
        ]
        self._kw_re = re.compile(r"\b(" + "|".join(keywords) + r")\b")

        builtins = [
            "abs", "all", "any", "bool", "dict", "enumerate", "float",
            "int", "isinstance", "len", "list", "max", "min", "print",
            "range", "set", "str", "sum", "tuple", "zip"
        ]
        self._builtin_re = re.compile(r"\b(" + "|".join(builtins) + r")\b")
        self._func_re = re.compile(r"\bdef\s+([A-Za-z0-9_]+)")
        self._num_re = re.compile(r"\b[0-9]+(\.[0-9]+)?\b")
        self._single_str_re = re.compile(r'("(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\')')
        self._comment_re = re.compile(r"#[^\n]*")

    def highlightBlock(self, text):
        state = self.previousBlockState()
        offset = 0

        # Handle continuing triple-quoted docstrings
        if state == 1:  # Inside """
            end = text.find('"""')
            if end == -1:
                self.setFormat(0, len(text), self._docstring_format)
                self.setCurrentBlockState(1)
                return
            else:
                self.setFormat(0, end + 3, self._docstring_format)
                offset = end + 3
                state = 0
        elif state == 2:  # Inside '''
            end = text.find("'''")
            if end == -1:
                self.setFormat(0, len(text), self._docstring_format)
                self.setCurrentBlockState(2)
                return
            else:
                self.setFormat(0, end + 3, self._docstring_format)
                offset = end + 3
                state = 0

        sub = text[offset:]
        comment_pos = sub.find("#")
        tq_double = sub.find('"""')
        tq_single = sub.find("'''")

        # Check if a new triple-quote block opens before any comment
        tq_idx = -1
        tq_delim = None
        tq_state = 0

        if tq_double != -1 and (comment_pos == -1 or tq_double < comment_pos):
            tq_idx = tq_double
            tq_delim = '"""'
            tq_state = 1
        if tq_single != -1 and (comment_pos == -1 or tq_single < comment_pos):
            if tq_idx == -1 or tq_single < tq_idx:
                tq_idx = tq_single
                tq_delim = "'''"
                tq_state = 2

        if tq_idx != -1:
            # Highlight preceding code normally
            self._highlight_normal(text[offset:offset + tq_idx], offset)
            # Look for closing delimiter on the same line
            close_idx = text.find(tq_delim, offset + tq_idx + 3)
            if close_idx == -1:
                self.setFormat(offset + tq_idx, len(text) - (offset + tq_idx), self._docstring_format)
                self.setCurrentBlockState(tq_state)
                return
            else:
                length = (close_idx + 3) - (offset + tq_idx)
                self.setFormat(offset + tq_idx, length, self._docstring_format)
                rem_offset = close_idx + 3
                self._highlight_normal(text[rem_offset:], rem_offset)
                self.setCurrentBlockState(0)
                return

        # Normal line: no unclosed triple quote
        self._highlight_normal(sub, offset)
        self.setCurrentBlockState(0)

    def _highlight_normal(self, text, start_pos):
        if not text:
            return

        # 1. Numbers
        for m in self._num_re.finditer(text):
            self.setFormat(start_pos + m.start(), m.end() - m.start(), self._num_format)

        # 2. Builtins
        for m in self._builtin_re.finditer(text):
            self.setFormat(start_pos + m.start(), m.end() - m.start(), self._builtin_format)

        # 3. Keywords
        for m in self._kw_re.finditer(text):
            self.setFormat(start_pos + m.start(), m.end() - m.start(), self._kw_format)

        # 4. Function definitions
        for m in self._func_re.finditer(text):
            self.setFormat(start_pos + m.start(1), m.end(1) - m.start(1), self._func_format)

        # 5. Single-line strings
        for m in self._single_str_re.finditer(text):
            self.setFormat(start_pos + m.start(), m.end() - m.start(), self._string_format)

        # 6. Comments (highest priority over preceding syntax matches on that span)
        for m in self._comment_re.finditer(text):
            self.setFormat(start_pos + m.start(), m.end() - m.start(), self._comment_format)


class CodeEditor(QPlainTextEdit):
    """Text editor with Python tabs (4 spaces) and auto-indentation."""

    def __init__(self, parent=None):
        super().__init__(parent)
        font = QFont("Consolas", 11)
        font.setStyleHint(QFont.Monospace)
        self.setFont(font)
        self.setTabStopDistance(self.fontMetrics().horizontalAdvance(" ") * 4)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setStyleSheet(
            "QPlainTextEdit { background-color: #FFFFFF; color: #1E293B; "
            "border: 1px solid #D1D5DB; border-radius: 8px; padding: 10px; "
            "font-family: 'Consolas', 'Courier New', monospace; font-size: 13px; }"
        )

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Tab:
            self.insertPlainText("    ")
            return
        elif event.key() == Qt.Key_Backtab:
            cursor = self.textCursor()
            cursor.movePosition(cursor.StartOfLine, cursor.KeepAnchor)
            text = cursor.selectedText()
            if text.startswith("    "):
                cursor.insertText(text[4:])
            elif text.startswith(" "):
                cursor.insertText(text.lstrip(" "))
            return
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter):
            cursor = self.textCursor()
            cursor.select(cursor.LineUnderCursor)
            line = cursor.selectedText()
            indent = ""
            for char in line:
                if char in (" ", "\t"):
                    indent += char
                else:
                    break
            if line.rstrip().endswith(":"):
                indent += "    "
            super().keyPressEvent(event)
            self.insertPlainText(indent)
            return

        super().keyPressEvent(event)


class CustomFunctionDialog(QDialog):
    """
    Modal editor dialog for creating and modifying custom visualization metrics.
    Pure white background throughout with clearly structured step-by-step instructions.
    """

    def __init__(self, metric_id: str = None, parent=None):
        super().__init__(parent)
        self.metric_id = metric_id
        self.saved_metric_id = None
        self.saved_metric_name = None

        self.setWindowTitle("Custom Analysis Function - Visualisation & Parameters Builder")
        self.setMinimumSize(960, 740)
        self.resize(1040, 800)

        # Pure white background throughout dialog
        self.setStyleSheet(
            "QDialog { background-color: #FFFFFF; } "
            "QWidget { background-color: #FFFFFF; font-family: 'Inter', 'Segoe UI', sans-serif; } "
            "QLabel { background-color: transparent; } "
            "QFrame { background-color: #FFFFFF; }"
        )

        self._build_ui()
        self._load_initial_content()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(16)

        # ── Header ────────────────────────────────────────────
        header_layout = QVBoxLayout()
        header_layout.setSpacing(4)

        title_text = "Edit Custom Function" if self.metric_id else "Add Your Own Function"
        title = QLabel(title_text)
        title.setFont(QFont("Inter", 18, QFont.Bold))
        title.setStyleSheet("color: #111827;")

        subtitle = QLabel(
            "Follow the step-by-step instructions in the code template below. "
            "Your function will integrate with the Visualisation Screen and Parameters Sidebar, "
            "and will be permanently saved to your local copy of the app."
        )
        subtitle.setStyleSheet("color: #6B7280; font-size: 13px;")
        subtitle.setWordWrap(True)

        header_layout.addWidget(title)
        header_layout.addWidget(subtitle)
        layout.addLayout(header_layout)

        # ── Identity Form (Pure White Background) ─────────────
        form_frame = QFrame()
        form_frame.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 8px; padding: 10px; }"
        )
        form_layout = QHBoxLayout(form_frame)
        form_layout.setContentsMargins(14, 10, 14, 10)
        form_layout.setSpacing(20)

        name_col = QVBoxLayout()
        name_col.setSpacing(4)
        name_lbl = QLabel("Function Name (Shown in Metric Dropdown):")
        name_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #374151;")
        self._name_input = QLineEdit()
        self._name_input.setPlaceholderText("e.g. Velocity Autocorrelation Function")
        self._name_input.setFixedHeight(38)
        self._name_input.setStyleSheet(
            "QLineEdit { background: #FFFFFF; border: 1px solid #D1D5DB; border-radius: 6px; padding: 0 10px; font-size: 13px; color: #111827; }"
            "QLineEdit:focus { border: 1px solid #3B5BDB; }"
        )
        self._name_input.textChanged.connect(self._on_name_changed)
        name_col.addWidget(name_lbl)
        name_col.addWidget(self._name_input)
        form_layout.addLayout(name_col, 2)

        file_col = QVBoxLayout()
        file_col.setSpacing(4)
        file_lbl = QLabel("Saved File Location:")
        file_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #374151;")
        self._file_lbl = QLabel("custom_metrics/")
        self._file_lbl.setStyleSheet("color: #4B5563; font-family: monospace; font-size: 12px; padding: 8px 0;")
        file_col.addWidget(file_lbl)
        file_col.addWidget(self._file_lbl)
        form_layout.addLayout(file_col, 1)

        layout.addWidget(form_frame)

        # ── Code Editor ───────────────────────────────────────
        editor_header = QHBoxLayout()
        editor_lbl = QLabel("Code Template (Visualisation Screen & Parameters Sidebar):")
        editor_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #374151;")
        editor_header.addWidget(editor_lbl)
        editor_header.addStretch()
        layout.addLayout(editor_header)

        self._code_editor = CodeEditor()
        self._highlighter = PythonSyntaxHighlighter(self._code_editor.document())
        layout.addWidget(self._code_editor, 1)

        # ── Status / Validation Output (Pure White Background) ─
        self._status_frame = QFrame()
        self._status_frame.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 6px; padding: 8px 12px; }"
        )
        status_layout = QHBoxLayout(self._status_frame)
        status_layout.setContentsMargins(10, 6, 10, 6)

        self._status_lbl = QLabel("Template loaded. Follow the step comments in the code and click 'Add to App Permanently'.")
        self._status_lbl.setStyleSheet("color: #4B5563; font-size: 12px;")
        status_layout.addWidget(self._status_lbl)
        layout.addWidget(self._status_frame)

        # ── Action Buttons ────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self._btn_reset = QPushButton("Reset to Template")
        self._btn_reset.setStyleSheet(
            "QPushButton { background: #FFFFFF; border: 1px solid #D1D5DB; border-radius: 6px; padding: 8px 14px; color: #374151; font-size: 13px; }"
            "QPushButton:hover { background: #F9FAFB; }"
        )
        self._btn_reset.clicked.connect(self._reset_to_template)

        self._btn_test = QPushButton("Test Syntax")
        self._btn_test.setStyleSheet(
            "QPushButton { background: #FFFFFF; border: 1px solid #D1D5DB; border-radius: 6px; padding: 8px 14px; color: #374151; font-size: 13px; font-weight: 500; }"
            "QPushButton:hover { background: #F9FAFB; }"
        )
        self._btn_test.clicked.connect(self._test_syntax)

        btn_row.addWidget(self._btn_reset)
        btn_row.addWidget(self._btn_test)
        btn_row.addStretch()

        self._btn_cancel = QPushButton("Cancel")
        self._btn_cancel.setStyleSheet(
            "QPushButton { background: #FFFFFF; border: 1px solid #D1D5DB; border-radius: 6px; padding: 8px 16px; color: #4B5563; font-size: 13px; }"
            "QPushButton:hover { background: #F9FAFB; }"
        )
        self._btn_cancel.clicked.connect(self.reject)

        save_label = "Save Changes" if self.metric_id else "Add to App Permanently"
        self._btn_save = QPushButton(save_label)
        self._btn_save.setStyleSheet(
            "QPushButton { background: #3B5BDB; border: none; border-radius: 6px; padding: 8px 20px; color: white; font-weight: 600; font-size: 13px; }"
            "QPushButton:hover { background: #2F4AC7; }"
        )
        self._btn_save.clicked.connect(self._on_save)

        btn_row.addWidget(self._btn_cancel)
        btn_row.addWidget(self._btn_save)
        layout.addLayout(btn_row)

    def _load_initial_content(self):
        if self.metric_id:
            metric = custom_metrics_manager.get_custom_metric(self.metric_id)
            if metric:
                self._name_input.setText(metric["name"])
                self._code_editor.setPlainText(metric["code"])
                self._file_lbl.setText(f"custom_metrics/{metric['filename']}")
                self._status_lbl.setText("Loaded existing function code.")
                return

        # Default template mode
        self._name_input.setText("Velocity Autocorrelation Function (VACF)")
        self._code_editor.setPlainText(custom_metrics_manager.DEFAULT_TEMPLATE_CODE)
        self._update_filename_label()

    def _on_name_changed(self, text):
        self._update_filename_label()

    def _update_filename_label(self):
        name = self._name_input.text().strip()
        mod_id = self.metric_id or custom_metrics_manager.sanitize_function_id(name)
        self._file_lbl.setText(f"custom_metrics/{mod_id}.py")

    def _reset_to_template(self):
        reply = QMessageBox.question(
            self,
            "Reset Template",
            "Are you sure you want to discard your changes and reload the default code template?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self._code_editor.setPlainText(custom_metrics_manager.DEFAULT_TEMPLATE_CODE)
            self._name_input.setText("Velocity Autocorrelation Function (VACF)")
            self._status_lbl.setText("Template reloaded.")
            self._status_frame.setStyleSheet(
                "QFrame { background-color: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 6px; padding: 8px 12px; }"
            )
            self._status_lbl.setStyleSheet("color: #4B5563; font-size: 12px;")

    def _test_syntax(self) -> bool:
        code = self._code_editor.toPlainText()
        is_valid, msg = custom_metrics_manager.validate_code(code)
        if is_valid:
            self._status_lbl.setText("✓ Syntax valid: plotting function and code structure verified.")
            self._status_lbl.setStyleSheet("color: #16A34A; font-weight: 600; font-size: 12px;")
            self._status_frame.setStyleSheet(
                "QFrame { background-color: #FFFFFF; border: 1px solid #86EFAC; border-radius: 6px; padding: 8px 12px; }"
            )
            return True
        else:
            self._status_lbl.setText(f"✗ {msg}")
            self._status_lbl.setStyleSheet("color: #DC2626; font-weight: 500; font-size: 12px;")
            self._status_frame.setStyleSheet(
                "QFrame { background-color: #FFFFFF; border: 1px solid #FCA5A5; border-radius: 6px; padding: 8px 12px; }"
            )
            return False

    def _on_save(self):
        name = self._name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Missing Name", "Please provide a name for your custom function.")
            self._name_input.setFocus()
            return

        code = self._code_editor.toPlainText().strip()
        if not code:
            QMessageBox.warning(self, "Empty Code", "Please enter code for your custom function.")
            return

        if not self._test_syntax():
            reply = QMessageBox.question(
                self,
                "Syntax Warning",
                "There are validation issues in the code. Do you still wish to save?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        success, res_id, metric_info = custom_metrics_manager.save_custom_metric(
            name=name, code=code, metric_id=self.metric_id
        )

        if not success:
            QMessageBox.critical(self, "Save Error", f"Could not save custom function:\n{res_id}")
            return

        self.saved_metric_id = res_id
        self.saved_metric_name = name
        self.accept()
