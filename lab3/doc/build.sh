#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if ! command -v pdflatex &>/dev/null; then
    echo "Ошибка: pdflatex не найден в PATH." >&2
    echo "Установите TeX Live на Arch Linux:" >&2
    echo "  sudo pacman -S texlive-basic texlive-bin texlive-latex texlive-latexrecommended texlive-latexextra texlive-langcyrillic texlive-fontsrecommended texlive-mathscience texlive-bibtexextra" >&2
    exit 1
fi

echo "==> Компиляция отчёта: проход 1 (сбор ссылок и метаданных)..."
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null

echo "==> Компиляция отчёта: проход 2 (построение оглавления и номеров страниц)..."
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null

echo "==> Успешно! Сгенерирован файл: ${SCRIPT_DIR}/main.pdf"
