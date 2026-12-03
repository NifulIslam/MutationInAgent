from __future__ import annotations

from pathlib import Path

import libcst as cst
from libcst.metadata import MetadataWrapper, ParentNodeProvider, PositionProvider, ScopeProvider

from mutation_apply.defaults import DEFAULTS, DefaultParam
from mutation_apply.schema import OPERATORS, OperatorSpec
#variable names that hold prompts
TEMPLATE_NAMES = {
    "template",
    "prompt",
    "answer_template",
    "question_template",
    "system_prompt",
    "user_prompt",
}
MEMORY_CALLEES = set(next(spec.domain for spec in OPERATORS if spec.name == "memory module"))
TARGET_FILENAMES = {"agent.py", "tools.py", "database.py"}
HF_MODEL_VARIANTS = ("gpt2", "distilgpt2", "facebook/opt-125m")
AGENT_FACTORIES = {
    "initialize_agent", "AgentExecutor", "create_agent", "create_react_agent",
    "create_structured_chat_agent", "create_openai_functions_agent",
    "create_openai_tools_agent", "create_self_ask_with_search_agent",
}

# collects all python files in the source directory (customize it based on the directory structure )
def collect_python_files(source: Path) -> list[Path]:
    source = source.resolve()
    if source.is_file():
        if source.suffix != ".py":
            raise SystemExit(f"{source} is not a Python file")
        return [source]
    if not source.is_dir():
        raise SystemExit(f"source path does not exist: {source}")
    found = []
    for path in sorted(source.rglob("*.py")):
        if any(part in {".git", "__pycache__", ".venv", "mutants"} for part in path.parts):
            continue
        if path.name == "run_buggy.py":
            continue
        if path.name in TARGET_FILENAMES or path.name == "run_fixed.py":
            found.append(path)
    if not found:
        raise SystemExit(
            f"no agent.py, tools.py, database.py, or run_fixed.py files under {source}"
        )
    return found

# in case of dotted names, we need to get the last name. It indicates the actual fuction name (e.g. langchain.chat_models.ChatOpenAI -> ChatOpenAI)
def _last_name(node: cst.BaseExpression) -> str:
    if isinstance(node, cst.Name):
        return node.value
    if isinstance(node, cst.Attribute):
        return node.attr.value
    return ""

# opposite of last name. 
def _root_name(node: cst.BaseExpression) -> str:
    current = node
    while isinstance(current, cst.Attribute):
        current = current.value
    if isinstance(current, cst.Name):
        return current.value
    return ""

# checks if the node is a simple expression (e.g. integer, float, string)
def _simple(node: cst.BaseExpression) -> bool:
    if isinstance(node, (cst.Integer, cst.Float, cst.SimpleString, cst.List, cst.Tuple, cst.Dict)):
        return True
    if isinstance(node, cst.Name) and node.value in {"True", "False", "None"}:
        return True
    if isinstance(node, cst.Attribute):
        return True
    if isinstance(node, cst.UnaryOperation) and isinstance(node.operator, (cst.Minus, cst.Plus)):
        return isinstance(node.expression, (cst.Integer, cst.Float))
    return False

# different libraries use the same argument names. It makes sure that the argument name is valid for the operator (not from the same parameter outside the operator list)
def _passes_filter(spec: OperatorSpec, func: cst.BaseExpression) -> bool:
    if not spec.callee_filter:
        return True
    last = _last_name(func)
    root = _root_name(func)
    return last in spec.callee_filter or root in spec.callee_filter

# in syntax tree, certain characters in string is not replaced correctly. (e.g. My name is {name}. (name is not replaced)). It returns the correct string.
def _string_text(node: cst.BaseExpression) -> str | None:
    if isinstance(node, cst.SimpleString):
        try:
            value = node.evaluated_value
        except Exception:
            return None
        if isinstance(value, str):
            return value
    return None

# walks through the syntax tree and collects all the nodes that are candidates for mutation
class _Finder(cst.CSTVisitor):
    METADATA_DEPENDENCIES = (PositionProvider, ParentNodeProvider, ScopeProvider)

    def __init__(self, module: cst.Module, path: Path, root: Path, specs: list[OperatorSpec], explicit: set[str]):
        self.module = module
        self.path = path
        self.root = root
        self.specs = specs
        self.explicit = explicit
        self.sites: list[dict] = []
        self.imported: dict[str, tuple[str, str]] = {}

    def _assignment(self, binding):
        parent = self.get_metadata(ParentNodeProvider, binding.node, None)
        if isinstance(parent, cst.AssignTarget):
            assignment = self.get_metadata(ParentNodeProvider, parent, None)
            if isinstance(assignment, cst.Assign) and len(assignment.targets) == 1:
                return assignment
        if isinstance(parent, cst.AnnAssign):
            return parent
        return None

    def _bound_string(self, value):
        if not isinstance(value, cst.Name):
            return None
        scope = self.get_metadata(ScopeProvider, value, None)
        if scope is None:
            return None
        bindings = list(scope[value.value])
        if len(bindings) != 1:
            return None
        assignment = self._assignment(bindings[0])
        if assignment is not None and isinstance(assignment.value, cst.SimpleString):
            return assignment
        return None

    def _scope_context(self, node):
        current = node
        while current is not None:
            if isinstance(current, cst.FunctionDef):
                return self.module.code_for_node(current)[:12000]
            current = self.get_metadata(ParentNodeProvider, current, None)
        return self.module.code[:12000]

    def _huggingface_model(self, node):
        if not isinstance(node.func, cst.Attribute) or node.func.attr.value != "from_pretrained":
            return
        owner = _last_name(node.func.value)
        imported = self.imported.get(owner)
        if imported is not None:
            owner = imported[1]
        if not (owner.startswith("AutoModel") or owner in {"PreTrainedModel", "GPT2LMHeadModel", "LlamaForCausalLM"}):
            return
        spec = next((s for s in self.specs if s.name == "model name"), None)
        if spec is None:
            return
        positional = [a for a in node.args if a.keyword is None and not a.star]
        argument = next((a for a in node.args if a.keyword is not None and a.keyword.value in {"pretrained_model_name_or_path", "model_name_or_path"}), positional[0] if positional else None)
        if argument is None:
            return
        target = argument.value
        assignment = self._bound_string(target)
        if assignment is not None:
            # Mutate the binding so model and tokenizer references stay aligned.
            target = assignment.value
        if not isinstance(target, cst.SimpleString):
            return
        self._add(spec, assignment or argument, role="value", current_node=target,
                  callee="from_pretrained", keyword="pretrained_model_name_or_path")
        self.sites[-1].update(model_backend="huggingface", model_variants=list(HF_MODEL_VARIANTS))

    def _message_placeholder(self, node):
        name = _last_name(node.func)
        canonical = self.imported.get(name, (None, name))[1]
        if canonical != "MessagesPlaceholder":
            return
        spec = next((s for s in self.specs if s.name == "prompt variable"), None)
        if spec is None:
            return
        positional = [a for a in node.args if a.keyword is None and not a.star]
        argument = next((a for a in node.args if a.keyword is not None and a.keyword.value == "variable_name"), positional[0] if positional else None)
        variable = _string_text(argument.value) if argument is not None else None
        if not variable or not variable.isidentifier():
            return
        self._add(spec, node, role="call", current_node=node, callee=name, keyword="variable_name")
        self.sites[-1].update(
            structural_mutation="message_placeholder", expression_mutation=True,
            force_model=True, variable_name=variable,
            placeholder_callee=self.module.code_for_node(node.func),
            llm_context=self._scope_context(node),
            guidance="Change only this placeholder expression. You may interpolate the same variable as a text message tuple, e.g. ('human', '{" + variable + "}'), or change the MessagesPlaceholder variable name. Do not rewrite surrounding messages or rename unrelated variables.",
        )

    def _missing_retriever(self, assignment):
        if not isinstance(assignment.value, cst.List) or assignment.value.elements:
            return
        target = assignment.targets[0].target
        if not isinstance(target, cst.Name):
            return
        scope = self.get_metadata(ScopeProvider, target, None)
        if scope is None:
            return
        bindings = list(scope[target.value])
        if len(bindings) != 1:
            return  # Do not guess which reassignment reaches the agent.
        # An empty list is a tool-list site only if it is actually passed to an agent.
        used = False
        for binding in bindings:
            if binding.node is not target:
                continue
            for access in binding.references:
                arg = self.get_metadata(ParentNodeProvider, access.node, None)
                call = self.get_metadata(ParentNodeProvider, arg, None) if arg is not None else None
                if not isinstance(arg, cst.Arg) or not isinstance(call, cst.Call):
                    continue
                callee = _last_name(call.func)
                if callee not in AGENT_FACTORIES:
                    continue
                if arg.keyword is not None and arg.keyword.value == "tools":
                    used = True
                elif arg.keyword is None:
                    positional = [a for a in call.args if a.keyword is None and not a.star]
                    index = next((i for i, a in enumerate(positional) if a is arg), -1)
                    used |= index == (0 if callee == "initialize_agent" else 1) and callee != "AgentExecutor"
        if not used:
            return
        position = self.get_metadata(PositionProvider, assignment).start
        retrievers = []
        for binding in scope.assignments:
            if len(list(scope[binding.name])) != 1:
                continue
            definition = self._assignment(binding)
            if definition is None or not isinstance(definition.value, cst.Call):
                continue
            if self.get_metadata(PositionProvider, definition).start.line >= position.line:
                continue
            if _last_name(definition.value.func) == "as_retriever":
                retrievers.append(binding.name)
        if not retrievers:
            return
        spec = next((s for s in self.specs if s.name == "retriever tool"), None)
        if spec is None:
            return
        self._add(spec, assignment, role="value", current_node=assignment.value,
                  callee="<tool list>", keyword=target.value)
        self.sites[-1].update(
            structural_mutation="missing_retriever_tool", expression_mutation=True,
            force_model=True, available_retrievers=sorted(set(retrievers)),
            required_import={"module": "langchain.tools.retriever", "add": "create_retriever_tool", "remove": None},
            llm_context=self._scope_context(assignment),
            guidance="Replace only the empty tool list with [create_retriever_tool(existing_retriever, 'retrieve_documents', 'Search the available documents.')]. Use one of the available_retrievers; do not construct a new store or change the agent.",
        )

    def _add(self, spec: OperatorSpec, node: cst.CSTNode, *, role: str, current_node: cst.BaseExpression | cst.Name, callee: str, keyword: str | None):
        if not self.explicit and not _simple(current_node) and role == "value":
            return
        position = self.get_metadata(PositionProvider, current_node, None)
        if position is None:
            position = self.get_metadata(PositionProvider, node)
        current = self.module.code_for_node(current_node)
        context = self.module.code_for_node(node)
        if len(context) > 400:
            context = context[:400] + " ..."
        relative = str(self.path.relative_to(self.root)) if self.path != self.root else self.path.name
        self.sites.append(
            {
                "operator": spec.name,
                "path": str(self.path),
                "relative": relative,
                "line": position.start.line,
                "column": position.start.column,
                "role": role,
                "callee": callee,
                "keyword": keyword,
                "current": current,
                "context": context,
                "simple": _simple(current_node) if isinstance(current_node, cst.BaseExpression) else True,
            }
        )

    def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
        if node.module is None or isinstance(node.names, cst.ImportStar):
            return
        module = self.module.code_for_node(node.module)
        for alias in node.names:
            local = alias.asname.name.value if alias.asname else alias.name.value
            self.imported[local] = (module, alias.name.value)

    # A parameter left out of a call still has the library default on that function.
    def _omitted_rows(self, node: cst.Call) -> list[DefaultParam]:
        func = node.func
        if isinstance(func, cst.Name):
            found = self.imported.get(func.value)
            if found is None:
                return []
            module, name = found
            return [row for row in DEFAULTS if row.module == module and row.callable == name]
        if isinstance(func, cst.Attribute) and isinstance(func.value, cst.Name):
            found = self.imported.get(func.value.value)
            if found is not None:
                module, name = found
                qualified = f"{name}.{func.attr.value}"
                rows = [row for row in DEFAULTS if row.module == module and row.callable == qualified]
                if rows:
                    return rows
            return self._method_rows(func.attr.value)
        if isinstance(func, cst.Attribute):
            return self._method_rows(func.attr.value)
        return []

    def _method_rows(self, name: str) -> list[DefaultParam]:
        modules = {module for module, _name in self.imported.values()}
        rows = [row for row in DEFAULTS if row.callable == name and row.module in modules]
        if len({row.module for row in rows}) > 1:
            return []
        return rows

    def _add_omitted(self, node: cst.Call) -> None:
        present = {arg.keyword.value for arg in node.args if arg.keyword is not None}
        specs = {spec.name: spec for spec in self.specs}
        for row in self._omitted_rows(node):
            spec = specs.get(row.operator)
            if spec is None or any(name in present for name in row.aliases):
                continue
            position = self.get_metadata(PositionProvider, node)
            call = self.module.code_for_node(node)
            context = call if len(call) <= 400 else call[:400] + " ..."
            relative = str(self.path.relative_to(self.root)) if self.path != self.root else self.path.name
            self.sites.append(
                {
                    "operator": spec.name,
                    "path": str(self.path),
                    "relative": relative,
                    "line": position.start.line,
                    "column": position.start.column,
                    "role": "omitted",
                    "callee": _last_name(node.func),
                    "keyword": row.parameter,
                    "current": row.default,
                    "call": call,
                    "context": context,
                    "simple": True,
                    "default": row.default,
                }
            )

    def visit_Call(self, node: cst.Call) -> None:
        self._huggingface_model(node)
        self._message_placeholder(node)
        last = _last_name(node.func)
        root = _root_name(node.func)
        for spec in self.specs:
            callee_hit = last in spec.domain or last in spec.callees
            if callee_hit and spec.name not in {"prompt template", "prompt variable"}:
                if spec.callee_filter and root not in spec.callee_filter and last not in spec.callee_filter:
                    pass
                elif spec.name == "service context" and last == "from_defaults" and root != "ServiceContext":
                    pass
                elif spec.role == "callee" and last in spec.domain:
                    self._add(spec, node, role="callee", current_node=node.func, callee=last, keyword=None)
                elif spec.open_ended and last in spec.callees:
                    self._add(spec, node, role="call", current_node=node, callee=last, keyword=None)
            if spec.name == "top_k" and last in MEMORY_CALLEES:
                continue
            if not _passes_filter(spec, node.func):
                continue
            positional = 0
            for arg in node.args:
                if arg.keyword is None:
                    if (
                        spec.name == "agent type"
                        and last == "initialize_agent"
                        and positional == 2
                        and _simple(arg.value)
                    ):
                        self._add(
                            spec,
                            node,
                            role="value",
                            current_node=arg.value,
                            callee=last,
                            keyword=None,
                        )
                    positional += 1
                    continue
                keyword = arg.keyword.value
                if keyword in spec.arg_names and spec.role != "callee":
                    if spec.name == "top_k" and keyword == "k" and last in MEMORY_CALLEES:
                        continue
                    if spec.name == "model name" and not isinstance(arg.value, cst.SimpleString):
                        continue
                    role = spec.role if spec.role in {"keyword", "placeholder"} else "value"
                    if role == "placeholder" and "{" not in (_string_text(arg.value) or ""):
                        continue
                    if spec.name == "prompt template" and keyword == "prompt" and last not in spec.callees:
                        continue
                    target = arg.keyword if role == "keyword" else arg.value
                    self._add(spec, arg, role=role, current_node=target, callee=last, keyword=keyword)
                if (
                    spec.dict_keys
                    and keyword in {"search_kwargs", "search_kwarg", "retriever_kwargs"}
                    and isinstance(arg.value, cst.Dict)
                ):
                    for element in arg.value.elements:
                        if not isinstance(element, cst.DictElement):
                            continue
                        key_text = _string_text(element.key) if isinstance(element.key, cst.BaseExpression) else None
                        key_name = key_text
                        if isinstance(element.key, cst.Name):
                            key_name = element.key.value
                        if key_name in spec.dict_keys:
                            self._add(
                                spec,
                                element,
                                role="value",
                                current_node=element.value,
                                callee=last,
                                keyword=f"{keyword}.{key_name}",
                            )
        self._add_omitted(node)

    def visit_Assign(self, node: cst.Assign) -> None:
        if len(node.targets) != 1 or not isinstance(node.targets[0].target, cst.Name):
            return
        self._missing_retriever(node)
        name = node.targets[0].target.value
        for spec in self.specs:
            if spec.name == "prompt template" and name.lower() in TEMPLATE_NAMES and isinstance(node.value, cst.SimpleString):
                self._add(spec, node, role="value", current_node=node.value, callee="<assign>", keyword=name)
                continue
            if spec.name == "prompt variable" and isinstance(node.value, cst.SimpleString):
                text = _string_text(node.value) or ""
                if "{" in text and (name.lower() in TEMPLATE_NAMES or "context" in text or "question" in text):
                    self._add(
                        spec,
                        node,
                        role="placeholder",
                        current_node=node.value,
                        callee="<assign>",
                        keyword=name,
                    )
                continue
            if name not in spec.arg_names or spec.role != "value" or spec.callee_filter:
                continue
            if spec.kind not in {"number", "bool", "enum", "string"}:
                continue
            if spec.name == "model name" and not isinstance(node.value, cst.SimpleString):
                continue
            self._add(spec, node, role="value", current_node=node.value, callee="<assign>", keyword=name)

    def visit_SimpleString(self, node: cst.SimpleString) -> None:
        text = _string_text(node) or ""
        for spec in self.specs:
            if spec.name == "completions endpoint" and "/v1/" in text:
                self._add(spec, node, role="substring", current_node=node, callee="<string>", keyword=None)
            if spec.name == "tokenizer" and text in spec.domain:
                self._add(spec, node, role="value", current_node=node, callee="<string>", keyword=None)


def locate(
    files: list[Path], root: Path, specs: list[OperatorSpec], explicit: set[str]
) -> tuple[list[dict], list[dict]]:
    sites: list[dict] = []
    errors: list[dict] = []
    for path in files:
        source = path.read_text()
        try:
            module = cst.parse_module(source)
        except cst.ParserSyntaxError as exc:
            errors.append({"path": str(path), "error": f"does not parse: {exc}"})
            continue
        wrapper = MetadataWrapper(module)
        finder = _Finder(module, path, root, specs, explicit)
        wrapper.visit(finder)
        sites.extend(finder.sites)
        from mutation_apply.extensions import extension_sites
        sites.extend(extension_sites(module, path, root, specs))
    unique = []
    seen = set()
    for site in sites:
        key = (
            site["operator"],
            site["path"],
            site["line"],
            site["column"],
            site["role"],
            site.get("keyword"),
            site["current"],
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(site)
    unique.sort(key=lambda item: (item["operator"], item["relative"], item["line"], item["column"]))
    return unique, errors
