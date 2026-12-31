package engine

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"strconv"
	"strings"
	"testing"
)

func TestPipelineRegistrationABI(t *testing.T) {
	fset := token.NewFileSet()
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}

	structFields := make(map[string]bool)
	var newPipeFn *ast.FuncDecl
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		for _, decl := range file.Decls {
			switch d := decl.(type) {
			case *ast.GenDecl:
				if d.Tok != token.TYPE {
					continue
				}
				for _, spec := range d.Specs {
					ts, ok := spec.(*ast.TypeSpec)
					if !ok || ts.Name.Name != "Pipelines" {
						continue
					}
					st, ok := ts.Type.(*ast.StructType)
					if !ok {
						continue
					}
					for _, f := range st.Fields.List {
						star, ok := f.Type.(*ast.StarExpr)
						if !ok {
							continue
						}
						sel, ok := star.X.(*ast.SelectorExpr)
						if !ok || sel.Sel.Name != "ComputePipeline" {
							continue
						}
						for _, fn := range f.Names {
							structFields[fn.Name] = true
						}
					}
				}
			case *ast.FuncDecl:
				if d.Recv == nil && d.Name.Name == "NewPipelines" {
					newPipeFn = d
				}
			}
		}
	}

	if len(structFields) == 0 {
		t.Fatal("no *vk.ComputePipeline fields found in Pipelines struct")
	}
	if newPipeFn == nil || newPipeFn.Body == nil {
		t.Fatal("NewPipelines function not found")
	}

	assigned := make(map[string]bool)
	pipeNames := make(map[string]bool)
	sizeofCount := 0

	ast.Inspect(newPipeFn.Body, func(n ast.Node) bool {
		switch node := n.(type) {
		case *ast.AssignStmt:
			for _, lhs := range node.Lhs {
				if sel, ok := lhs.(*ast.SelectorExpr); ok {
					if id, ok := sel.X.(*ast.Ident); ok && id.Name == "p" && structFields[sel.Sel.Name] {
						assigned[sel.Sel.Name] = true
					}
				}
			}
		case *ast.UnaryExpr:
			if node.Op == token.AND {
				if sel, ok := node.X.(*ast.SelectorExpr); ok {
					if id, ok := sel.X.(*ast.Ident); ok && id.Name == "p" && structFields[sel.Sel.Name] {
						assigned[sel.Sel.Name] = true
					}
				}
			}
		case *ast.CallExpr:
			sel, ok := node.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			if sel.Sel.Name == "SetPipelineName" && len(node.Args) == 2 {
				if lit, ok := node.Args[1].(*ast.BasicLit); ok && lit.Kind == token.STRING {
					if pname, err := strconv.Unquote(lit.Value); err == nil {
						if pipeNames[pname] {
							t.Errorf("duplicate pipeline name %q", pname)
						}
						pipeNames[pname] = true
					}
				}
			}
			if sel.Sel.Name == "Sizeof" {
				sizeofCount++
			}
		case *ast.CompositeLit:
			// Count string literal names inside pipeline spec slices.
			if len(node.Elts) >= 4 {
				last := node.Elts[len(node.Elts)-1]
				if lit, ok := last.(*ast.BasicLit); ok && lit.Kind == token.STRING {
					if pname, err := strconv.Unquote(lit.Value); err == nil {
						if pipeNames[pname] {
							t.Errorf("duplicate pipeline name %q", pname)
						}
						pipeNames[pname] = true
					}
				}
			}
		}
		return true
	})

	for f := range structFields {
		if !assigned[f] {
			t.Errorf("Pipelines.%s is never initialized in NewPipelines", f)
		}
	}
	if sizeofCount < len(structFields) {
		t.Errorf("found %d unsafe.Sizeof calls in NewPipelines, expected at least %d", sizeofCount, len(structFields))
	}
	if len(pipeNames) < len(structFields) {
		t.Errorf("found %d unique pipeline names in NewPipelines, expected at least %d", len(pipeNames), len(structFields))
	}
	t.Logf("verified %d Pipelines fields, %d unique names, %d Sizeof calls", len(structFields), len(pipeNames), sizeofCount)
}
