CXX = g++
CXXFLAGS = -march=native -O3 -funroll-loops -std=c++14
BINDIR = ./bin
LENGTH ?= 64

fixedguesslib: fixedguesslib.o
	@$(CXX) -shared $(CXXFLAGS) $(BINDIR)/fixedguesslib.o -o $(BINDIR)/$@-$(LENGTH).so
	@rm -f $(BINDIR)/fixedguesslib.o
	@echo "Compilation finished."

fixedguesslib.o: fixedguesslib.cpp
	@mkdir -p $(BINDIR)
	@$(CXX) -fPIC $(CXXFLAGS) -Dmaxn=$(LENGTH) -c fixedguesslib.cpp -o $(BINDIR)/fixedguesslib.o

.PHONY: clean
clean:
	rm -rf $(BINDIR)
