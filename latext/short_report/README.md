# COMP 4102 report

`main.tex` is the final project report, *Learning at Test Time, Not Train Time*. It is the group's
report (`COMP 4102 project report .odt`) set in LaTeX to the course guidelines
(`COMP4102_Final_Project_Guidelines.pdf`), with every number taken from the reproductions in
`experiments/{resnet,levit,vit,cnn}`. References are in `refs.bib`, IEEE style.

Build from this directory; bibtex needs the second and third passes:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The figures and Table 1 are the pgfplots diagrams in `../diagrams/`, which read
`experiments/<profile>/tables/*.csv` at compile time, so they follow the data when
`tnt report` regenerates the tables. `../diagrams/gallery.tex` renders every diagram, including
those the report does not use.
