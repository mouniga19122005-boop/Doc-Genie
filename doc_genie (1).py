"""
Doc-Genie: Intelligent Python Documentation Assistant
======================================================
AST-powered, context-aware docstring generator.

Install dependencies:
    pip install gradio reportlab

Run:
    python doc_genie.py
"""

import ast
import re
import os
import io
import json
import textwrap
import tempfile
import traceback
from typing import Optional
from dataclasses import dataclass, field
from datetime import date


# ─────────────────────────── DATA CLASSES ──────────────────────────────────

@dataclass
class ParamInfo:
    name: str
    annotation: Optional[str] = None
    default: Optional[str] = None


@dataclass
class FunctionInfo:
    name: str
    params: list = field(default_factory=list)
    return_annotation: Optional[str] = None
    decorators: list = field(default_factory=list)
    is_async: bool = False
    is_method: bool = False
    is_classmethod: bool = False
    is_staticmethod: bool = False
    is_property: bool = False
    raises: list = field(default_factory=list)
    yields: bool = False
    returns_value: bool = False
    lineno: int = 0
    body_summary: str = ""
    existing_docstring: Optional[str] = None
    class_name: Optional[str] = None


# ─────────────────────────── AST ANALYZER ──────────────────────────────────

class ASTAnalyzer(ast.NodeVisitor):
    """Deep Python source analysis using the Abstract Syntax Tree."""

    def __init__(self):
        self.functions: list = []
        self._class_stack: list = []

    def visit_ClassDef(self, node):
        self._class_stack.append(node.name)
        self.generic_visit(node)
        self._class_stack.pop()

    def visit_AsyncFunctionDef(self, node):
        self._process_function(node, is_async=True)

    def visit_FunctionDef(self, node):
        self._process_function(node, is_async=False)

    def _process_function(self, node, is_async):
        decorators = [self._unparse(d) for d in node.decorator_list]
        is_classmethod = "classmethod" in decorators
        is_staticmethod = "staticmethod" in decorators
        is_property = "property" in decorators or any(
            d.endswith(".setter") or d.endswith(".deleter") for d in decorators
        )

        params = []
        args = node.args
        defaults_offset = len(args.args) - len(args.defaults)

        for i, arg in enumerate(args.args):
            if arg.arg in ("self", "cls"):
                continue
            ann = self._unparse(arg.annotation) if arg.annotation else None
            default = None
            if i >= defaults_offset:
                default = self._unparse(args.defaults[i - defaults_offset])
            params.append(ParamInfo(name=arg.arg, annotation=ann, default=default))

        if args.vararg:
            ann = self._unparse(args.vararg.annotation) if args.vararg.annotation else None
            params.append(ParamInfo(name=f"*{args.vararg.arg}", annotation=ann))
        if args.kwarg:
            ann = self._unparse(args.kwarg.annotation) if args.kwarg.annotation else None
            params.append(ParamInfo(name=f"**{args.kwarg.arg}", annotation=ann))

        return_ann = self._unparse(node.returns) if node.returns else None
        raises, yields, returns_value, body_summary = self._analyze_body(node)

        existing = None
        if (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)):
            existing = node.body[0].value.value

        info = FunctionInfo(
            name=node.name, params=params,
            return_annotation=return_ann, decorators=decorators,
            is_async=is_async,
            is_method=bool(self._class_stack),
            is_classmethod=is_classmethod,
            is_staticmethod=is_staticmethod,
            is_property=is_property,
            raises=raises, yields=yields, returns_value=returns_value,
            lineno=node.lineno, body_summary=body_summary,
            existing_docstring=existing,
            class_name=self._class_stack[-1] if self._class_stack else None,
        )
        self.functions.append(info)
        self.generic_visit(node)

    def _analyze_body(self, node):
        raises, yields, returns_value, ops = [], False, False, []

        for child in ast.walk(node):
            if isinstance(child, ast.Raise) and child.exc:
                exc = self._unparse(child.exc).split("(")[0]
                if exc not in raises:
                    raises.append(exc)
            elif isinstance(child, (ast.Yield, ast.YieldFrom)):
                yields = True
            elif isinstance(child, ast.Return) and child.value is not None:
                returns_value = True
            elif isinstance(child, ast.Call):
                fn = self._unparse(child.func)
                ops.append(fn.split(".")[-1] if "." in fn else fn)

        op_set = set(ops)
        parts = []
        if op_set & {"read","write","open","close","load","save","dump","dumps","loads"}:
            parts.append("performs I/O operations")
        if op_set & {"sqrt","pow","log","exp","sum","max","min","abs","round"}:
            parts.append("performs mathematical computations")
        if op_set & {"get","post","put","delete","patch","request","fetch"}:
            parts.append("makes HTTP requests")
        if op_set & {"query","execute","commit","rollback","insert","update","select"}:
            parts.append("interacts with a database")

        return raises, yields, returns_value, "; ".join(parts)

    @staticmethod
    def _unparse(node) -> str:
        try:
            return ast.unparse(node)
        except Exception:
            return "..."


# ──────────────────────── DOCSTRING GENERATOR ──────────────────────────────

class DocstringGenerator:

    ACTION_MAP = {
        "get":"Retrieve","fetch":"Fetch","load":"Load","read":"Read",
        "set":"Set","update":"Update","save":"Save","write":"Write",
        "store":"Store","create":"Create","make":"Create","build":"Build",
        "generate":"Generate","produce":"Generate","delete":"Delete",
        "remove":"Remove","clear":"Clear","reset":"Reset","init":"Initialize",
        "parse":"Parse","process":"Process","handle":"Handle","check":"Check",
        "validate":"Validate","verify":"Verify","is":"Check whether",
        "has":"Check whether","can":"Check whether","should":"Determine whether",
        "calculate":"Calculate","compute":"Compute","convert":"Convert",
        "transform":"Transform","format":"Format","render":"Render",
        "send":"Send","post":"Send","upload":"Upload","download":"Download",
        "export":"Export","import":"Import","run":"Run","execute":"Execute",
        "start":"Start","stop":"Stop","close":"Close","open":"Open",
        "connect":"Connect","disconnect":"Disconnect","register":"Register",
        "sort":"Sort","filter":"Filter","search":"Search","find":"Find",
        "add":"Add","append":"Append","insert":"Insert","pop":"Remove and return",
        "test":"Test","log":"Log","display":"Display","show":"Display",
        "enable":"Enable","disable":"Disable","encode":"Encode","decode":"Decode",
        "encrypt":"Encrypt","decrypt":"Decrypt","compress":"Compress",
        "decompress":"Decompress","merge":"Merge","split":"Split","join":"Join",
        "compare":"Compare","notify":"Notify","emit":"Emit","dispatch":"Dispatch",
        "subscribe":"Subscribe","serialize":"Serialize","deserialize":"Deserialize",
    }

    SPECIAL_METHODS = {
        "__init__": "Initialize a new {cls} instance.",
        "__str__": "Return a human-readable string representation.",
        "__repr__": "Return an unambiguous string representation.",
        "__len__": "Return the number of items.",
        "__getitem__": "Get item by key or index.",
        "__setitem__": "Set item by key or index.",
        "__delitem__": "Delete item by key or index.",
        "__contains__": "Check if an item is contained.",
        "__iter__": "Return an iterator over items.",
        "__next__": "Return the next item from the iterator.",
        "__enter__": "Enter the runtime context.",
        "__exit__": "Exit the runtime context and handle any exceptions.",
        "__call__": "Call the object as a function.",
        "__eq__": "Check equality with another object.",
        "__hash__": "Return a hash value for the object.",
    }

    EXCEPTION_DESCRIPTIONS = {
        "ValueError": "If one or more arguments contain invalid values",
        "TypeError": "If an argument has an incompatible type",
        "KeyError": "If the specified key does not exist",
        "IndexError": "If the index is out of range",
        "AttributeError": "If the required attribute does not exist",
        "FileNotFoundError": "If the specified file cannot be found",
        "PermissionError": "If the operation lacks necessary permissions",
        "IOError": "If an I/O error occurs during file operations",
        "OSError": "If an OS-level error occurs",
        "RuntimeError": "If an unexpected error occurs at runtime",
        "NotImplementedError": "If the method is not implemented in a subclass",
        "StopIteration": "When the iterator is exhausted",
        "TimeoutError": "If the operation exceeds the allowed time limit",
        "ConnectionError": "If the network connection fails",
        "ImportError": "If a required module cannot be imported",
        "ZeroDivisionError": "If division or modulo by zero is attempted",
        "RecursionError": "If the maximum recursion depth is exceeded",
    }

    def __init__(self, style: str = "google"):
        self.style = style.lower()

    def generate(self, info: FunctionInfo) -> str:
        summary = self._make_summary(info)
        extended = self._make_extended(info)
        if self.style == "numpy":
            return self._build_numpy(info, summary, extended)
        return self._build_google(info, summary, extended)

    def _make_summary(self, info: FunctionInfo) -> str:
        name = info.name
        if name in self.SPECIAL_METHODS:
            return self.SPECIAL_METHODS[name].format(cls=info.class_name or "object")

        for dec in info.decorators:
            if dec.endswith(".setter"):
                return f"Set the {self._words(name)}."
            if dec.endswith(".deleter"):
                return f"Delete the {self._words(name)}."
        if info.is_property:
            return f"Get the {self._words(name)}."

        parts = self._split(name)
        verb = parts[0].lower() if parts else name
        action = self.ACTION_MAP.get(verb, verb.capitalize())
        subject = " ".join(parts[1:]).replace("_", " ") if len(parts) > 1 else "the operation"
        prefix = "Asynchronously " if info.is_async else ""
        return f"{prefix}{action} {subject}."

    def _make_extended(self, info: FunctionInfo) -> str:
        parts = []
        if info.body_summary:
            parts.append(f"This function {info.body_summary}.")
        if info.is_async:
            parts.append("This is a coroutine; it must be awaited.")
        if info.yields:
            parts.append("This is a generator function that yields values lazily.")
        return ("\n".join(parts) + "\n\n") if parts else ""

    def _build_google(self, info: FunctionInfo, summary: str, extended: str) -> str:
        lines = [summary, ""]
        if extended.strip():
            lines.extend(extended.rstrip().splitlines())
            lines.append("")

        if info.params:
            lines.append("Args:")
            for p in info.params:
                type_hint = f" ({p.annotation})" if p.annotation else ""
                default_note = f". Defaults to ``{p.default}``" if p.default is not None else ""
                desc = self._param_desc(p, info)
                lines.append(f"    {p.name.lstrip('*')}{type_hint}: {desc}{default_note}.")
            lines.append("")

        if info.yields:
            ret = info.return_annotation or "Any"
            lines += ["Yields:", f"    {ret}: Generated values.", ""]
        elif info.returns_value or info.return_annotation:
            ret = info.return_annotation or "Any"
            desc = self._return_desc(ret, info)
            lines += ["Returns:", f"    {ret}: {desc}.", ""]

        if info.raises:
            lines.append("Raises:")
            for exc in info.raises:
                lines.append(f"    {exc}: {self.EXCEPTION_DESCRIPTIONS.get(exc, f'When a {exc} occurs')}.")
            lines.append("")

        note = self._make_note(info)
        if note:
            lines += ["Note:", f"    {note}", ""]

        example = self._make_example(info)
        if example:
            lines += ["Example:", f"    >>> {example}", ""]

        while lines and lines[-1] == "":
            lines.pop()
        return '"""' + "\n".join(lines) + '\n"""'

    def _build_numpy(self, info: FunctionInfo, summary: str, extended: str) -> str:
        lines = [summary]
        if extended.strip():
            lines.append("")
            lines.extend(extended.rstrip().splitlines())

        if info.params:
            lines += ["", "Parameters", "----------"]
            for p in info.params:
                type_hint = f" : {p.annotation}" if p.annotation else ""
                lines.append(f"{p.name.lstrip('*')}{type_hint}")
                desc = self._param_desc(p, info)
                suffix = f" (default: ``{p.default}``)" if p.default is not None else ""
                lines.append(f"    {desc}{suffix}.")

        if info.yields:
            ret = info.return_annotation or "Any"
            lines += ["", "Yields", "------", ret, "    Generated values."]
        elif info.returns_value or info.return_annotation:
            ret = info.return_annotation or "Any"
            lines += ["", "Returns", "-------", ret, f"    {self._return_desc(ret, info)}."]

        if info.raises:
            lines += ["", "Raises", "------"]
            for exc in info.raises:
                lines += [exc, f"    {self.EXCEPTION_DESCRIPTIONS.get(exc, f'When a {exc} occurs')}."]

        note = self._make_note(info)
        if note:
            lines += ["", "Notes", "-----", note]

        example = self._make_example(info)
        if example:
            lines += ["", "Examples", "--------", f">>> {example}"]

        while lines and lines[-1] == "":
            lines.pop()
        return '"""' + "\n".join(lines) + '\n"""'

    def _param_desc(self, p: ParamInfo, info: FunctionInfo) -> str:
        n = p.name.lower().lstrip("*")
        t = (p.annotation or "").lower()
        w = self._words(n)
        if "path" in n or "file" in n:       return f"Path to the {w} file"
        if "url" in n or "endpoint" in n:    return f"URL of the {w}"
        if "timeout" in n:                   return "Maximum seconds to wait before a timeout"
        if "callback" in n or n == "fn":     return "Callable invoked when the operation completes"
        if "config" in n or "cfg" in n:      return "Configuration mapping or object"
        if "kwargs" in n:                    return "Additional keyword arguments"
        if "args" in n:                      return "Additional positional arguments"
        if "verbose" in n or "debug" in n:   return "Enable verbose output when ``True``"
        if "encoding" in n:                  return "Character encoding (e.g., ``'utf-8'``)"
        if "sep" in n or "delim" in n:       return "Delimiter character"
        if n in ("n", "count", "num"):       return "Number of items"
        if "max" in n:                       return f"Maximum allowed {w}"
        if "min" in n:                       return f"Minimum allowed {w}"
        if "bool" in t:                      return f"Flag to enable {w}"
        if "int" in t or "float" in t:       return f"Numeric {w} value"
        if "str" in t:                       return f"String {w}"
        if "list" in t or "tuple" in t:      return f"Sequence of {w}"
        if "dict" in t:                      return f"Mapping of {w}"
        return f"The {w} to use"

    def _return_desc(self, ret_type: str, info: FunctionInfo) -> str:
        t = ret_type.lower()
        n = info.name.lower()
        if "bool" in t:
            return "``True`` if condition is met, ``False`` otherwise"
        if "none" in t:   return "This function does not return a value"
        if "list" in t:   return "Collection of computed results"
        if "dict" in t:   return "Mapping of keys to results"
        if "str" in t:    return "Formatted string result"
        if "int" in t or "float" in t: return "Computed numeric result"
        subject = " ".join(self._split(n)[1:]) or "result"
        return f"The computed {subject}"

    def _make_note(self, info: FunctionInfo) -> str:
        notes = []
        if info.is_classmethod:  notes.append("Call on the class, not an instance.")
        if info.is_staticmethod: notes.append("Does not access instance or class state.")
        if info.is_async:        notes.append("Must be awaited from an async context.")
        return " ".join(notes)

    def _make_example(self, info: FunctionInfo) -> str:
        args = []
        for p in info.params[:3]:
            n = p.name.lstrip("*")
            t = (p.annotation or "").lower()
            if p.default is not None:
                args.append(f"{n}={p.default}")
            elif "str" in t:   args.append(f'"{n}_value"')
            elif "int" in t:   args.append("42")
            elif "float" in t: args.append("3.14")
            elif "bool" in t:  args.append("True")
            elif "list" in t:  args.append("[]")
            elif "dict" in t:  args.append("{}")
            else:              args.append(n)
        call = f"{info.name}({', '.join(args)})"
        if info.class_name: call = f"obj.{call}"
        if info.is_async:   call = f"await {call}"
        return call

    @staticmethod
    def _split(name: str) -> list:
        s = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
        return [w for w in re.split(r"[_\s]+", s.lower()) if w]

    def _words(self, name: str) -> str:
        return " ".join(self._split(name.lstrip("*")))


# ──────────────────────── CODE PATCHER ─────────────────────────────────────

class CodePatcher:

    def patch(self, source: str, style: str = "google", skip_existing: bool = False):
        try:
            tree = ast.parse(source)
        except SyntaxError as e:
            return source, [{"error": str(e)}]

        analyzer = ASTAnalyzer()
        analyzer.visit(tree)
        gen = DocstringGenerator(style)
        results = []
        lines = source.splitlines(keepends=True)

        for info in reversed(analyzer.functions):
            # Re-find node
            func_node = None
            for node in ast.walk(tree):
                if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and node.lineno == info.lineno and node.name == info.name):
                    func_node = node
                    break
            if func_node is None:
                continue

            docstring = gen.generate(info)
            has_doc = (func_node.body
                       and isinstance(func_node.body[0], ast.Expr)
                       and isinstance(func_node.body[0].value, ast.Constant))

            if has_doc:
                if skip_existing:
                    results.append({"function": info.name, "status": "skipped"})
                    continue
                existing_node = func_node.body[0]
                start = existing_node.lineno - 1
                end = existing_node.end_lineno
                indent = self._indent(lines, func_node.body[0].lineno - 1)
                lines[start:end] = [self._apply_indent(docstring, indent) + "\n"]
                results.append({"function": info.name, "status": "replaced"})
            else:
                insert_at = func_node.body[0].lineno - 1
                indent = self._indent(lines, insert_at)
                lines.insert(insert_at, self._apply_indent(docstring, indent) + "\n")
                results.append({"function": info.name, "status": "inserted"})

        return "".join(lines), results

    def _indent(self, lines, idx):
        for i in range(idx, min(idx + 5, len(lines))):
            s = lines[i].lstrip()
            if s:
                return lines[i][: len(lines[i]) - len(s)]
        return "    "

    def _apply_indent(self, docstring, indent):
        result = []
        for i, line in enumerate(docstring.splitlines()):
            result.append((indent + line) if (i > 0 and line.strip()) else
                          (indent + line) if i == 0 else line)
        return "\n".join(result)


# ──────────────────────── PDF EXPORTER ─────────────────────────────────────

def export_pdf(functions: list, style: str, out_path: str) -> str:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib.colors import HexColor, white
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table,
            TableStyle, HRFlowable, PageBreak
        )
        from reportlab.lib.enums import TA_CENTER
    except ImportError:
        return None, "ReportLab not installed. Run: pip install reportlab"

    PURPLE = HexColor("#7C3AED")
    CYAN   = HexColor("#06B6D4")
    DARK   = HexColor("#0D1117")
    MUTED  = HexColor("#64748B")
    LIGHT  = HexColor("#F8FAFC")
    CODE_BG = HexColor("#1E1E2E")
    CODE_FG = HexColor("#CDD6F4")

    def ps(name, **kw):
        return ParagraphStyle(name, **kw)

    gen = DocstringGenerator(style)
    doc = SimpleDocTemplate(out_path, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2.5*cm, bottomMargin=2.5*cm)
    story = []

    # Cover
    story.append(Spacer(1, 3*cm))
    story.append(Paragraph("Doc-Genie", ps("t", fontSize=36, leading=44,
                  textColor=PURPLE, fontName="Helvetica-Bold", alignment=TA_CENTER)))
    story.append(Spacer(1, 0.4*cm))
    story.append(Paragraph("Intelligent Documentation Assistant",
                  ps("s", fontSize=14, textColor=MUTED, alignment=TA_CENTER)))
    story.append(Spacer(1, 1.5*cm))
    story.append(Paragraph(
        f"<b>{len(functions)}</b> function(s) &nbsp;•&nbsp; Style: <b>{style.title()}</b>"
        f" &nbsp;•&nbsp; {date.today().strftime('%B %d, %Y')}",
        ps("m", fontSize=11, textColor=DARK, alignment=TA_CENTER)))
    story.append(PageBreak())

    # TOC
    story.append(Paragraph("Table of Contents",
                  ps("toc", fontSize=18, fontName="Helvetica-Bold", textColor=DARK, spaceAfter=6)))
    story.append(HRFlowable(width="100%", thickness=1, color=PURPLE))
    story.append(Spacer(1, 0.4*cm))
    for i, info in enumerate(functions, 1):
        prefix = f"{info.class_name}." if info.class_name else ""
        story.append(Paragraph(
            f'<font color="#7C3AED"><b>{i}.</b></font> {prefix}{info.name}'
            f' <font color="#94A3B8">— line {info.lineno}</font>',
            ps("e", fontSize=10, leading=16, spaceAfter=2)))
    story.append(PageBreak())

    # Functions
    for i, info in enumerate(functions, 1):
        prefix = f"{info.class_name}." if info.class_name else ""
        async_tag = "async " if info.is_async else ""
        story.append(Paragraph(
            f'<font color="#94A3B8">{i}.</font>  '
            f'<font color="#7C3AED">{async_tag}</font><b>{prefix}{info.name}</b>',
            ps("fh", fontSize=16, fontName="Helvetica-Bold", textColor=DARK, spaceAfter=4)))

        meta = []
        if info.lineno: meta.append(f"Line {info.lineno}")
        if info.decorators: meta.append(f"@{', @'.join(info.decorators)}")
        if info.return_annotation: meta.append(f"→ {info.return_annotation}")
        story.append(Paragraph(" &nbsp;|&nbsp; ".join(
            f'<font color="#64748B">{m}</font>' for m in meta),
            ps("fm", fontSize=8, leading=12, spaceAfter=6)))

        if info.params:
            story.append(Paragraph("Parameters",
                ps("ph", fontSize=11, fontName="Helvetica-Bold", textColor=PURPLE, spaceAfter=4)))
            data = [["Name", "Type", "Default"]]
            for p in info.params:
                data.append([p.name.lstrip("*"), p.annotation or "—",
                              p.default if p.default is not None else "—"])
            t = Table(data, colWidths=[5*cm, 6*cm, 5*cm])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), PURPLE),
                ("TEXTCOLOR",  (0,0), (-1,0), white),
                ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
                ("FONTSIZE",   (0,0), (-1,-1), 9),
                ("ROWBACKGROUNDS", (0,1), (-1,-1), [LIGHT, white]),
                ("GRID",       (0,0), (-1,-1), 0.3, HexColor("#E2E8F0")),
                ("LEFTPADDING",(0,0), (-1,-1), 8),
                ("TOPPADDING", (0,0), (-1,-1), 5),
                ("BOTTOMPADDING",(0,0),(-1,-1), 5),
            ]))
            story.append(t)
            story.append(Spacer(1, 0.4*cm))

        docstring = gen.generate(info)
        cleaned = docstring.replace('"""', "").strip()
        story.append(Paragraph("Generated Docstring",
            ps("dh", fontSize=11, fontName="Helvetica-Bold", textColor=PURPLE, spaceAfter=4)))
        story.append(Paragraph(
            cleaned.replace("\n","<br/>").replace("    ","&nbsp;&nbsp;&nbsp;&nbsp;"),
            ps("ds", fontSize=8, leading=13, fontName="Courier",
               textColor=CODE_FG, backColor=CODE_BG,
               leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=4)))

        story.append(Spacer(1, 0.5*cm))
        story.append(HRFlowable(width="100%", thickness=0.5, color=HexColor("#E2E8F0")))
        story.append(Spacer(1, 0.5*cm))

    doc.build(story)
    return out_path, f"✅ PDF exported — {len(functions)} function(s)"


# ──────────────────────── GRADIO APP ───────────────────────────────────────

SAMPLE_CODE = '''import os, json
from typing import Optional, List, Dict, Any


class DataProcessor:

    def __init__(self, config: Dict[str, Any], verbose: bool = False):
        self.config = config
        self.verbose = verbose
        self._cache = {}

    def load_dataset(self, filepath: str, encoding: str = "utf-8") -> List[Dict]:
        data = []
        with open(filepath, "r", encoding=encoding) as f:
            for line in f:
                data.append(json.loads(line.strip()))
        return data

    def preprocess(self, records: List[Dict], max_records: int = None) -> List[Dict]:
        processed = []
        for i, record in enumerate(records):
            if max_records and i >= max_records:
                break
            if not isinstance(record, dict):
                raise ValueError(f"Expected dict, got {type(record)}")
            cleaned = {k: v for k, v in record.items() if v is not None}
            processed.append(cleaned)
        return processed

    def compute_statistics(self, values: List[float]) -> Dict[str, float]:
        if not values:
            raise ValueError("Values list cannot be empty")
        n = len(values)
        mean = sum(values) / n
        variance = sum((x - mean) ** 2 for x in values) / n
        return {"mean": mean, "variance": variance, "std": variance ** 0.5, "n": n}

    @classmethod
    def from_json_file(cls, path: str) -> "DataProcessor":
        with open(path) as f:
            config = json.load(f)
        return cls(config)

    @staticmethod
    def validate_schema(record: Dict, required_keys: List[str]) -> bool:
        return all(k in record for k in required_keys)

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def _generate_batches(self, data: List, batch_size: int = 32):
        for i in range(0, len(data), batch_size):
            yield data[i:i + batch_size]

    async def fetch_remote(self, url: str, timeout: int = 30) -> Dict:
        import asyncio
        await asyncio.sleep(0)
        return {"url": url, "status": "ok"}
'''

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
* { box-sizing: border-box; }
body, .gradio-container { background: #080c10 !important; font-family: 'Syne', sans-serif !important; }
.gradio-container { max-width: 1440px !important; margin: 0 auto !important; padding: 16px !important; }

/* Banner */
.dg-banner { background: linear-gradient(135deg,#12002a 0%,#080c10 50%,#001a20 100%);
  border:1px solid rgba(124,58,237,.35); border-radius:20px; padding:44px 52px;
  margin-bottom:20px; position:relative; overflow:hidden; }
.dg-banner::after { content:''; position:absolute; width:500px; height:500px;
  border-radius:50%; background:radial-gradient(ellipse,rgba(6,182,212,.08) 0%,transparent 70%);
  right:-100px; top:-150px; pointer-events:none; }
.dg-banner h1 { font-size:3rem; font-weight:800; letter-spacing:-.03em; margin:0 0 6px;
  background:linear-gradient(135deg,#c4b5fd,#67e8f9); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.dg-banner p { color:#94a3b8; font-size:1rem; margin:0 0 18px; }
.dg-chips { display:flex; gap:8px; flex-wrap:wrap; }
.dg-chip { background:rgba(124,58,237,.12); border:1px solid rgba(124,58,237,.3);
  color:#c4b5fd; padding:3px 11px; border-radius:99px; font-size:.75rem; font-weight:500; }

/* Tabs */
.tab-nav button { background:transparent !important; color:#475569 !important; border:none !important;
  font-family:'Syne',sans-serif !important; font-weight:600 !important; font-size:.9rem !important;
  padding:10px 22px !important; border-bottom:2px solid transparent !important; transition:all .2s !important; }
.tab-nav button.selected { color:#c4b5fd !important; border-bottom-color:#7c3aed !important; }

/* Code areas */
textarea, .cm-editor { font-family:'JetBrains Mono',monospace !important; font-size:.8rem !important;
  background:#0d1117 !important; color:#e2e8f0 !important; border:1px solid #1e293b !important; border-radius:10px !important; }

/* Buttons */
button.primary { background:linear-gradient(135deg,#7c3aed,#4338ca) !important; border:none !important;
  color:#fff !important; font-family:'Syne',sans-serif !important; font-weight:700 !important;
  border-radius:9px !important; padding:10px 26px !important; letter-spacing:.01em !important;
  transition:opacity .2s,transform .1s !important; }
button.primary:hover { opacity:.85 !important; transform:translateY(-1px) !important; }
button.secondary { background:#111827 !important; border:1px solid #1e293b !important;
  color:#64748b !important; font-family:'Syne',sans-serif !important; border-radius:9px !important; padding:10px 22px !important; }
button.secondary:hover { border-color:#7c3aed !important; color:#c4b5fd !important; }

/* Labels */
label span { color:#94a3b8 !important; font-family:'Syne',sans-serif !important;
  font-size:.82rem !important; font-weight:600 !important; letter-spacing:.02em !important; }

/* JSON */
.json-holder { background:#0d1117 !important; border-color:#1e293b !important; }

/* Radio */
.gr-radio span { color:#94a3b8 !important; font-family:'Syne',sans-serif !important; }

/* Footer */
.dg-foot { text-align:center; color:#1e293b; font-size:.75rem; padding:12px; margin-top:12px; }
"""

HEADER = """
<div class='dg-banner'>
  <h1>⚡ Doc-Genie</h1>
  <p>Intelligent Python Documentation Assistant — AST-powered, context-aware docstring generation</p>
  <div class='dg-chips'>
    <span class='dg-chip'>AST Analysis</span>
    <span class='dg-chip'>Google Style</span>
    <span class='dg-chip'>NumPy Style</span>
    <span class='dg-chip'>PDF Export</span>
    <span class='dg-chip'>Bulk Processing</span>
    <span class='dg-chip'>CI/CD Ready</span>
    <span class='dg-chip'>IDE Integrable</span>
  </div>
</div>
"""


def ui_analyze(code, style, skip_existing):
    if not code.strip():
        return "⚠️  Paste some Python code first.", {}, 0
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"❌  Syntax Error: {e}", {}, 0

    analyzer = ASTAnalyzer()
    analyzer.visit(tree)
    if not analyzer.functions:
        return "ℹ️  No functions found.", {}, 0

    gen = DocstringGenerator(style)
    out, summary = [], {}
    for info in analyzer.functions:
        if skip_existing and info.existing_docstring:
            summary[info.name] = "⏭ skipped"
            continue
        ds = gen.generate(info)
        pre = f"{info.class_name}." if info.class_name else ""
        out.append(f"{'─'*62}\n{'async ' if info.is_async else ''}def {pre}{info.name}(...)  ← line {info.lineno}\n{'─'*62}")
        out.append(ds)
        out.append("")
        summary[info.name] = "✅ generated"

    preview = "\n".join(out) if out else "⏭  All skipped."
    return preview, summary, len(analyzer.functions)


def ui_patch(code, style, skip_existing):
    if not code.strip():
        return gr.update(visible=False), gr.update(visible=False)
    patcher = CodePatcher()
    patched, results = patcher.patch(code, style, skip_existing)
    icons = {"inserted": "✅", "replaced": "♻️", "skipped": "⏭", "error": "❌"}
    status = "Patch Summary:\n" + "\n".join(
        f"  {icons.get(r.get('status',''), '?')} {r.get('function','?')} — {r.get('status','?')}"
        for r in results
    )
    return gr.update(value=patched, visible=True), gr.update(value=status, visible=True)


def ui_file(file_obj, style, skip_existing):
    if file_obj is None:
        return "", "⚠️  No file uploaded.", None
    with open(file_obj.name, "r", encoding="utf-8") as f:
        code = f.read()
    patcher = CodePatcher()
    patched, results = patcher.patch(code, style, skip_existing)
    count = sum(1 for r in results if r.get("status") in ("inserted", "replaced"))
    return patched, f"✅  {count} docstring(s) added/updated.", None


def ui_pdf(code, style):
    if not code.strip():
        return None, "⚠️  No code provided."
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return None, f"❌  Syntax Error: {e}"
    analyzer = ASTAnalyzer()
    analyzer.visit(tree)
    if not analyzer.functions:
        return None, "ℹ️  No functions found."
    path = os.path.join(tempfile.gettempdir(), "doc_genie_output.pdf")
    result_path, msg = export_pdf(analyzer.functions, style, path)
    return result_path, msg


def ui_inspect(code):
    if not code.strip():
        return {}
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {"error": str(e)}
    analyzer = ASTAnalyzer()
    analyzer.visit(tree)
    return {
        "total_functions": len(analyzer.functions),
        "functions": [
            {
                "name": i.name,
                "class": i.class_name,
                "line": i.lineno,
                "async": i.is_async,
                "property": i.is_property,
                "classmethod": i.is_classmethod,
                "staticmethod": i.is_staticmethod,
                "decorators": i.decorators,
                "params": [{"name": p.name, "type": p.annotation, "default": p.default} for p in i.params],
                "return_type": i.return_annotation,
                "raises": i.raises,
                "yields": i.yields,
                "body_summary": i.body_summary,
                "has_docstring": i.existing_docstring is not None,
            }
            for i in analyzer.functions
        ]
    }


def build_app():
    import gradio as gr

    with gr.Blocks(css=CSS, title="Doc-Genie", theme=gr.themes.Base()) as demo:
        gr.HTML(HEADER)

        with gr.Tabs(elem_classes="tab-nav"):

            # ── Live Editor ──────────────────────────────────────────────────
            with gr.TabItem("✏️  Live Editor"):
                with gr.Row():
                    code_in = gr.Code(label="Python Source", language="python",
                                      value=SAMPLE_CODE, lines=30)
                    preview_out = gr.Code(label="Generated Docstrings", language="python", lines=30)

                with gr.Row():
                    style_r = gr.Radio(["google","numpy"], value="google", label="Docstring Style")
                    skip_c  = gr.Checkbox(label="Skip functions with existing docstrings")
                    fn_count = gr.Number(label="Functions Found", value=0, interactive=False)

                with gr.Row():
                    prev_btn  = gr.Button("🔍  Preview Docstrings", variant="primary")
                    patch_btn = gr.Button("🔧  Patch Source Code",  variant="secondary")
                    clr_btn   = gr.Button("🗑  Clear",              variant="secondary")

                summary_j = gr.JSON(label="Analysis Summary")
                patched_c = gr.Code(label="Patched Code", language="python", lines=20, visible=False)
                patch_st  = gr.Textbox(label="Patch Status", lines=4, visible=False)

                prev_btn.click(ui_analyze, [code_in, style_r, skip_c],
                               [preview_out, summary_j, fn_count])
                patch_btn.click(ui_patch, [code_in, style_r, skip_c], [patched_c, patch_st])
                clr_btn.click(lambda: ("","",{},0, gr.update(visible=False), gr.update(visible=False)),
                              outputs=[code_in, preview_out, summary_j, fn_count, patched_c, patch_st])

            # ── File Upload ──────────────────────────────────────────────────
            with gr.TabItem("📁  File Upload"):
                gr.Markdown("### Upload a `.py` file for bulk docstring generation")
                with gr.Row():
                    file_in   = gr.File(label="Python File (.py)", file_types=[".py"])
                    with gr.Column():
                        f_style = gr.Radio(["google","numpy"], value="google", label="Style")
                        f_skip  = gr.Checkbox(label="Skip existing")
                        f_btn   = gr.Button("⚙️  Process File", variant="primary")
                f_out    = gr.Code(label="Patched Code", language="python", lines=25)
                f_status = gr.Textbox(label="Status", lines=4)
                f_btn.click(ui_file, [file_in, f_style, f_skip], [f_out, f_status, gr.File()])

            # ── PDF Export ───────────────────────────────────────────────────
            with gr.TabItem("📄  PDF Export"):
                gr.Markdown("### Export full API documentation as a styled PDF")
                with gr.Row():
                    pdf_code = gr.Code(label="Code to Document", language="python",
                                       value=SAMPLE_CODE, lines=20)
                    with gr.Column():
                        pdf_style = gr.Radio(["google","numpy"], value="google", label="Style")
                        pdf_btn   = gr.Button("📥  Generate PDF", variant="primary")
                        pdf_st    = gr.Textbox(label="Status", lines=3)
                pdf_file = gr.File(label="Download PDF")
                pdf_btn.click(ui_pdf, [pdf_code, pdf_style], [pdf_file, pdf_st])

            # ── AST Inspector ────────────────────────────────────────────────
            with gr.TabItem("🔬  AST Inspector"):
                gr.Markdown("### Deep structural analysis of your Python code")
                with gr.Row():
                    ins_code = gr.Code(label="Code", language="python",
                                       value=SAMPLE_CODE, lines=20)
                    ins_out  = gr.JSON(label="AST Analysis Result")
                gr.Button("🔍  Inspect", variant="primary").click(
                    ui_inspect, [ins_code], [ins_out])

            # ── CI/CD Guide ──────────────────────────────────────────────────
            with gr.TabItem("🚀  CI/CD & IDE"):
                gr.Markdown("""
## Integrating Doc-Genie

### Programmatic API
```python
from doc_genie import ASTAnalyzer, DocstringGenerator, CodePatcher

# Analyze
analyzer = ASTAnalyzer()
analyzer.visit(ast.parse(source))

# Generate
gen = DocstringGenerator(style="google")
for info in analyzer.functions:
    print(gen.generate(info))

# Patch file in-place
patcher = CodePatcher()
patched, results = patcher.patch(source, style="google", skip_existing=True)
```

### GitHub Actions
```yaml
- name: Auto-generate docstrings
  run: python doc_genie.py --input src/ --style google --skip-existing
```

### Pre-commit
```yaml
repos:
  - repo: local
    hooks:
      - id: doc-genie
        name: Doc-Genie
        entry: python doc_genie.py --patch
        language: python
        types: [python]
```

### CLI (coming soon)
```bash
python doc_genie.py --input mymodule.py --style numpy --export-pdf docs/api.pdf
```
                """)

        gr.HTML("<div class='dg-foot'>Doc-Genie v1.0 &nbsp;·&nbsp; AST + ReportLab + Gradio</div>")

    return demo


# ─── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        import gradio as gr
        app = build_app()
        print("\n🚀  Doc-Genie is running at http://localhost:7860\n")
        app.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
    except ImportError:
        print("\n⚠️  Gradio not installed. Running CLI demo instead...\n")
        print("Install dependencies:  pip install gradio reportlab\n")

        # CLI fallback demo
        analyzer = ASTAnalyzer()
        analyzer.visit(ast.parse(SAMPLE_CODE))
        gen = DocstringGenerator("google")
        print(f"Found {len(analyzer.functions)} functions:\n")
        for info in analyzer.functions:
            prefix = f"{info.class_name}." if info.class_name else ""
            print(f"{'─'*60}")
            print(f"def {prefix}{info.name}(...)  [line {info.lineno}]")
            print(f"{'─'*60}")
            print(gen.generate(info))
            print()
