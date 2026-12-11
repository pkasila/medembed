"""Regression checks for multipage LaTeX tables and document integrity."""
import unittest
from unittest.mock import patch

from medembed.reports.audit_coursework import (check_document_structure, check_input_protocol,
                             check_references, latex_table_to_markdown, table_rows)


class CourseworkAuditTests(unittest.TestCase):
    def test_repeated_heading_is_not_a_result(self):
        block = r"""\begin{longtable}{ll}
\caption{Контроль}\\
Пациенты & Результат \\
\endfirsthead
\continuedtableheading
Пациенты & Результат \\
\endhead
\hline\endlastfoot
50 & +0,1 \\
100 & +0,2 \\
\end{longtable}"""
        rows = table_rows(latex_table_to_markdown(block), "| Пациенты | Результат")
        self.assertEqual(rows, [["50", "+0,1"], ["100", "+0,2"]])

    def test_regular_heading_is_preserved(self):
        block = r"""\begin{longtable}{ll}
\caption{Контроль}\\
Пациенты & Результат \\
\endhead
50 & +0,1 \\
\end{longtable}"""
        self.assertEqual(table_rows(latex_table_to_markdown(block), "| Пациенты | Результат"),
                         [["50", "+0,1"]])

    def test_duplicate_and_missing_labels_rejected(self):
        for tex in (r"\label{a}\label{a}", r"\label{a}\ref{b}"):
            with self.assertRaises(ValueError):
                check_document_structure(tex)

    def test_local_link_with_fragment(self):
        check_document_structure(r"\href{../../../README.md\#section}{Описание}")
        with self.assertRaises(ValueError):
            check_document_structure(r"\href{README.md\#section}{Описание}")

    def test_only_declared_external_labels_are_accepted(self):
        check_document_structure(r"\label{local}\ref{supp-table}", {"supp-table"})
        with self.assertRaises(ValueError):
            check_document_structure(r"\ref{supp-missing}", {"supp-table"})

    def test_bibliography_follows_first_citation_including_appendices(self):
        first = r"\item\label{bib:chestx} ChestX-Det \url{https://example.org/1}"
        second = r"\item\label{bib:scarcity} Navigating Data Scarcity \url{https://example.org/2}"
        bibliography = r"""
\chapter*{Список использованных источников}
\begin{enumerate}
%s
%s
\end{enumerate}
\appendixheading{А}{Tests}
"""
        main = r"[\ref{bib:scarcity}]"
        appendix = r"[\ref{bib:chestx}]"
        check_references(main + bibliography % (second, first) + appendix)
        with self.assertRaisesRegex(ValueError, "order of first citation"):
            check_references(main + bibliography % (first, second) + appendix)
        with self.assertRaisesRegex(ValueError, "Reference/citation mismatch"):
            check_references(main + bibliography % (first, second))

    def test_changed_or_missing_query_text_is_rejected(self):
        source = ("Chest X-ray with {q}. Chest X-ray without {q}. "
                  "Chest X-ray showing {d}.\n\n"
                  "| Подстановка q | Описание присутствия | Описание отсутствия |\n"
                  "| --- | --- | --- |\n| finding | present | absent |\n")
        with patch('medembed.reports.audit_coursework.load_json', return_value={
                'prompts': {'label': ['finding', 'present', 'absent']}}):
            check_input_protocol(source)
            for changed in (source.replace('present |', 'wrong |'),
                            source.replace('Chest X-ray without {q}.', '')):
                with self.assertRaises(ValueError):
                    check_input_protocol(changed)


if __name__ == "__main__":
    unittest.main()
