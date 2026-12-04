# Minimal makefile for Sphinx documentation
#
#   make html     build the site into build/html
#   make server   serve build/html on http://127.0.0.1:8000
#   make clean    remove the build and the generated API pages

SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = source
BUILDDIR      = build

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help server clean Makefile

server:
	python3 -m http.server 8000 --bind 127.0.0.1 --directory $(BUILDDIR)/html

clean:
	rm -rf $(BUILDDIR) $(SOURCEDIR)/modules

# Route all other targets (html, linkcheck, ...) to Sphinx.
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
