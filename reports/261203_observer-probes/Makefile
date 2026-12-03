.PHONY: all clean
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error literature.tex
clean:
	latexmk -C main.tex
	latexmk -C literature.tex
