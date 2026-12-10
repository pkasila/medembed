# Исходники курсовой

- `main.tex` и `supplement.tex` — точки входа основного текста и электронного приложения.
- `preamble.tex` — общие пакеты, макросы и оформление.
- `chapters/`, `appendices/`, `frontmatter.tex`, `conclusion.tex`, `references.tex` — содержимое документов.
- Численные фрагменты и рисунки генерируются из результатов в `runs/`.

Соберите оба PDF после завершения требуемых экспериментов:

```bash
medembed report build
```

Готовые документы появятся в `reports/coursework/build/main.pdf` и `reports/coursework/build/supplement.pdf`. Затем проверьте утверждения и ссылки:

```bash
medembed report audit
```

Сборка требует XeLaTeX и `pdfinfo`; аудит также требует Pandoc. Сценарий сборки не запускает обучающие эксперименты.
