#Token Class
class Token:
    def __init__(self, kind, value):
        self.kind = kind
        self.value = value
    def __repr__(self):
        return f"{self.kind}({self.value})"

#Lexer (Tokenizer)
class Lexer:
    def __init__(self, text):
        self.text = text
        self.pos = 0
        self.current_char = text[0] if text else None

    def advance(self):
        self.pos += 1
        self.current_char = self.text[self.pos] if self.pos < len(self.text) else None

    def skip_whitespace(self):
        while self.current_char is not None and self.current_char in ' \t\r':
            self.advance()

    def get_next_token(self):
        while self.current_char is not None:
            if self.current_char in ' \t\r':
                self.skip_whitespace()
                continue
            if self.current_char == '\n':
                self.advance()
                return Token('NEWLINE', '\n')
            if self.current_char == '"':
                return self.string() 
            if self.current_char in ['.', '-', ':', '+', '/', '=']:
                return self.dotdash_token()
            if self.current_char.isalpha() or self.current_char == '_':
                return self.identifier()
            if self.current_char.isdigit():
                return self.number()
            if self.current_char in '[],':
                ch = self.current_char
                self.advance()
                if ch == '[': return Token('LBRACK', ch)
                if ch == ']': return Token('RBRACK', ch)
                if ch == ',': return Token('COMMA', ch)

            raise Exception(f"Unknown character: {self.current_char}")
        return Token('EOF', None)

    def dotdash_token(self):
        seq = ''
        while self.current_char is not None and self.current_char in ['.', '-', ':', '+', '/', '=']:
            seq += self.current_char
            self.advance()

        # DFA checks for each token type
        if dfa_let(seq): return Token('LET', seq)
        if dfa_if(seq): return Token('IF', seq)
        if dfa_else(seq): return Token('ELSE', seq)
        if dfa_while(seq): return Token('WHILE', seq)
        if dfa_func(seq): return Token('FUNCTION', seq)
        if dfa_return(seq): return Token('RETURN', seq)
        if dfa_plus(seq): return Token('PLUS', seq)
        if dfa_minus(seq): return Token('MINUS', seq)
        if dfa_mult(seq): return Token('MULT', seq)
        if dfa_div(seq): return Token('DIV', seq)
        if dfa_assign(seq): return Token('ASSIGN', seq)
        if dfa_lt(seq): return Token('LT', seq)
        if dfa_gt(seq): return Token('GT', seq)
        if dfa_eq(seq): return Token('EQ', seq)
        if dfa_print(seq): return Token('PRINT', seq)
        if dfa_blockend(seq): return Token('BLOCKEND', seq)

        raise Exception(f"Error: Invalid dot-dash sequence '{seq}'")

    def identifier(self):
        result = ''
        while self.current_char is not None and (self.current_char.isalnum() or self.current_char == '_'):
            result += self.current_char
            self.advance()
        return Token('ID', result)

    def number(self):
        result = ''
        while self.current_char is not None and self.current_char.isdigit():
            result += self.current_char
            self.advance()
        return Token('NUMBER', int(result))

    def tokenize(self):
        tokens = []
        while True:
            tok = self.get_next_token()
            if tok.kind == 'EOF':
                break
            if tok.kind != 'NEWLINE':
                tokens.append(tok)
        return tokens
    
    def string(self):
        self.advance()  # skip opening quote
        result = ''
        while self.current_char is not None and self.current_char != '"':
            result += self.current_char
            self.advance()
        if self.current_char != '"':
            raise Exception("Unterminated string literal")
        self.advance()  # skip closing quote
        return Token('STRING', result)

# DFA functions using explicit state transitions
def dfa_let(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '-': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_if(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '.': state = 's2'
        elif state == 's2' and ch == '-': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_else(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '-': state = 's1'
        elif state == 's1' and ch == '.': state = 's2'
        elif state == 's2' and ch == '.': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_while(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '-': state = 's2'
        elif state == 's2' and ch == '-': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_func(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '.': state = 's2'
        elif state == 's2' and ch == '.': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_return(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '-': state = 's1'
        elif state == 's1' and ch == '.': state = 's2'
        elif state == 's2' and ch == '-': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_plus(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '+': state = 's2'
        elif state == 's2' and ch == '.': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_minus(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '-': state = 's2'
        elif state == 's2' and ch == '.': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_mult(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '.': state = 's2'
        elif state == 's2' and ch == '+': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_div(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '.': state = 's2'
        elif state == 's2' and ch == '=': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_assign(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '/': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_lt(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == ':': state = 's1'
        elif state == 's1' and ch == '.': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_gt(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == ':': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_eq(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '=': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_print(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '+': state = 'accept'
        else: return False
    return state == 'accept'


def dfa_blockend(seq):
    state = 'start'
    for ch in seq:
        if state == 'start' and ch == '.': state = 's1'
        elif state == 's1' and ch == '.': state = 's2'
        elif state == 's2' and ch == ':': state = 'accept'
        else: return False
    return state == 'accept'


#AST Nodes
class ASTNode: pass
class Program(ASTNode):
    def __init__(self, statements):
        self.statements = statements
class LetStatement(ASTNode):
    def __init__(self, name, expr):
        self.name = name
        self.expr = expr
class IfStatement(ASTNode):
    def __init__(self, condition, if_body, else_body=None):
        self.condition = condition
        self.if_body = if_body
        self.else_body = else_body
class WhileStatement(ASTNode):
    def __init__(self, condition, body):
        self.condition = condition
        self.body = body
class FunctionDefinition(ASTNode):
    def __init__(self, name, body,args=None):
        self.name = name
        self.body = body
        self.args = args or []

class ExpressionStatement(ASTNode):
    def __init__(self, expr):
        self.expr = expr
class BinaryOperation(ASTNode):
    def __init__(self, left, operator, right):
        self.left = left
        self.operator = operator
        self.right = right
class Number(ASTNode):
    def __init__(self, value):
        self.value = value
class Variable(ASTNode):
    def __init__(self, name):
        self.name = name
class ReturnStatement(ASTNode):
    def __init__(self, expr):
        self.expr = expr
class PrintStatement(ASTNode):
    def __init__(self, expr):
        self.expr = expr
class AssignStatement(ASTNode):
    def __init__(self, name, expr):
        self.name = name
        self.expr = expr
class FunctionCall(ASTNode):
    def __init__(self, name, args):
        self.name = name
        self.args = args  # list of expressions
class StringLiteral(ASTNode):
    def __init__(self, value):
        self.value = value

#Parser
class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def current(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else Token('EOF', None)

    def eat(self, expected):
        tok = self.current()
        if tok.kind == expected:
            self.pos += 1
            return tok
        raise Exception(f"Error: Expected {expected}, but found {tok.kind}")

    def parse(self):
        return Program(self.statements(stop=[]))

    def statements(self, stop):
        stmts = []
        while self.current().kind != 'EOF' and self.current().kind not in stop:
            stmts.append(self.statement())
        return stmts
    
    def statement(self):
        tok = self.current()
        next_kind = self.tokens[self.pos + 1].kind if self.pos + 1 < len(self.tokens) else 'EOF'
    
        if tok.kind == 'LET':
            return self.let()
        if tok.kind == 'IF':
            return self.if_stmt()
        if tok.kind == 'WHILE':
            return self.while_stmt()
        if tok.kind == 'FUNCTION':
            return self.func()
        if tok.kind == 'RETURN':
            return self.return_stmt()
        if tok.kind == 'PRINT':
            return self.print_stmt()
        if tok.kind == 'ID' and next_kind == 'ASSIGN':
            return self.reassignment()
        if tok.kind == 'BLOCKEND':
            raise Exception("Unexpected BLOCKEND found outside/between any block")

        return ExpressionStatement(self.expr())


    def return_stmt(self):
        self.eat('RETURN')
        expr = self.expr()
        return ReturnStatement(expr)


    def let(self):
        self.eat('LET')
        name = self.eat('ID').value
        self.eat('ASSIGN')
        expr = self.expr()
        return LetStatement(name, expr)
    
    def if_stmt(self):
        self.eat('IF')
        cond = self.expr()

        if_body = self.statements(['ELSE', 'BLOCKEND'])
        else_body = None

        if self.current().kind == 'ELSE':
            self.eat('ELSE')
            else_body = self.statements(['BLOCKEND'])
            self.eat('BLOCKEND')

        elif self.current().kind == 'BLOCKEND':
            self.eat('BLOCKEND')

            if self.current().kind == 'ELSE':
                raise Exception("Error: ELSE cannot appear after IF is already closed")

        else:
            raise Exception("Error: IF must end with BLOCKEND or ELSE")

        return IfStatement(cond, if_body, else_body)
        
    def while_stmt(self):
        self.eat('WHILE')
        cond = self.expr()
        body = self.statements(['BLOCKEND'])
        self.eat('BLOCKEND') 
        return WhileStatement(cond, body)


    def func(self):
        self.eat('FUNCTION')
        name = self.eat('ID').value
        args = []
        if self.current().kind == 'LBRACK':
            self.eat('LBRACK')
            while self.current().kind != 'RBRACK':
                args.append(self.eat('ID').value)
                if self.current().kind == 'COMMA':
                    self.eat('COMMA')
            self.eat('RBRACK')
        body = self.statements(['BLOCKEND'])
        self.eat('BLOCKEND')
        node = FunctionDefinition(name, body,args)
        return node

    
    def print_stmt(self):
        self.eat('PRINT')
        expr = self.expr()
        return PrintStatement(expr)

    def reassignment(self):
        name = self.eat('ID').value
        self.eat('ASSIGN')
        expr = self.expr()
        return AssignStatement(name, expr)

    def expr(self):
        node = self.term()
        while self.current().kind in ('PLUS', 'MINUS', 'LT', 'GT', 'EQ'):
            op = self.current().kind
            self.eat(op)
            node = BinaryOperation(node, op, self.term())
        return node

    def term(self):
        node = self.factor()
        while self.current().kind in ('MULT', 'DIV'):
            op = self.current().kind
            self.eat(op)
            node = BinaryOperation(node, op, self.factor())
        return node
    
    def factor(self):
        tok = self.current()
        if tok.kind == 'NUMBER':
            self.eat('NUMBER')
            return Number(tok.value)
        if tok.kind == 'STRING':
            self.eat('STRING')
            return StringLiteral(tok.value)

        if tok.kind == 'ID':
            name = tok.value
            self.eat('ID')
            # Function call
            if self.current().kind == 'LBRACK':
                self.eat('LBRACK')
                args = []
                if self.current().kind != 'RBRACK':
                    args.append(self.expr())
                    while self.current().kind == 'COMMA':
                        self.eat('COMMA')
                        args.append(self.expr())
                self.eat('RBRACK')
                return FunctionCall(name, args)
            return Variable(name)

#semantic analyzer
class SemanticAnalyzer:
    def __init__(self):
        self.symbol_table = {}
        self.in_function = False

    def analyze(self, node):
        fn = getattr(self, f'analyze_{type(node).__name__}', self.analyze_unknown)
        return fn(node)

    def analyze_unknown(self, node):
        raise Exception(f"No semantic analysis for {type(node).__name__}")

    def analyze_Program(self, node):
        for stmt in node.statements:
            self.analyze(stmt)

    def analyze_LetStatement(self, node):
        if node.name in self.symbol_table:
            raise Exception(f"Variable '{node.name}' already declared.")
        expr_type = self.analyze(node.expr)
        self.symbol_table[node.name] = expr_type
        return expr_type

    def analyze_IfStatement(self, node):
        cond_type = self.analyze(node.condition)
        if cond_type != "bool":
            raise Exception("Condition in IF must be boolean.")
        for stmt in node.if_body:
            self.analyze(stmt)
        if node.else_body:
            for stmt in node.else_body:
                self.analyze(stmt)
        return None

    def analyze_WhileStatement(self, node):
        cond_type = self.analyze(node.condition)
        if cond_type != "bool":
            raise Exception("Condition in WHILE must be boolean.")
        for stmt in node.body:
            self.analyze(stmt)
        return None

    def analyze_FunctionDefinition(self, node):
        if node.name in self.symbol_table:
            raise Exception(f"Function '{node.name}' already declared.")

        self.symbol_table[node.name] = {"kind": "function", "return": None}

        old_table = self.symbol_table.copy()
        old_in_function = self.in_function
        self.in_function = True

        ret_type = None
        for arg in getattr(node, 'args', []):
            self.symbol_table[arg] = 'number'
        for stmt in node.body:
            t = self.analyze(stmt)
            if isinstance(stmt, ReturnStatement):
                ret_type = t

        self.symbol_table[node.name]["return"] = ret_type or "unknown"

        self.symbol_table = old_table
        self.in_function = old_in_function
        return "function"


    def analyze_ExpressionStatement(self, node):
        return self.analyze(node.expr)

    def analyze_BinaryOperation(self, node):
        left_type = self.analyze(node.left)
        right_type = self.analyze(node.right)

        if node.operator in ("PLUS", "MINUS", "MULT", "DIV"):
            if left_type == "number" and right_type == "number":
                return "number"
            elif node.operator == "PLUS" and left_type == "string" and right_type == "string":
                return "string"
            else:
                raise Exception(f"Type error: operator {node.operator} "
                                f"not supported for {left_type} and {right_type}")
        elif node.operator in ("LT", "GT", "EQ"):
            if left_type != right_type:
                raise Exception(f"Type error: cannot compare {left_type} with {right_type}")
            return "bool"

    def analyze_Number(self, node):
        return "number"

    def analyze_Variable(self, node):
        if node.name not in self.symbol_table:
            raise Exception(f"Variable '{node.name}' not declared.")
        return self.symbol_table[node.name]

    def analyze_ReturnStatement(self, node):
        if not self.in_function:
            raise Exception("Error: RETURN can only be used inside a function")
        return self.analyze(node.expr)

    def analyze_PrintStatement(self, node):
        return self.analyze(node.expr)

    def analyze_AssignStatement(self, node):
        expr_type = self.analyze(node.expr)
        if node.name not in self.symbol_table:
            raise Exception(f"Variable '{node.name}' not declared.")
        var_type = self.symbol_table[node.name]
        if expr_type != var_type:
            raise Exception(f"Type mismatch in assignment to '{node.name}' "
                            f"(expected {var_type}, got {expr_type}).")
        return var_type

    def analyze_FunctionCall(self, node):
        if node.name not in self.symbol_table:
            raise Exception(f"Function '{node.name}' not declared.") 
        entry = self.symbol_table[node.name]
        if isinstance(entry, dict) and entry["kind"] == "function":
            for arg in node.args:
                self.analyze(arg)
            return entry["return"] or "unknown"
        else:
            raise Exception(f"'{node.name}' is not a function.")

    def analyze_StringLiteral(self, node):
        return "string"

#Code Generator
class CodeGenerator:
    def __init__(self): self.level = 0
    def indent(self): return '    ' * self.level
    def generate(self, node):
        fn = getattr(self, f'gen_{type(node).__name__}', self.gen_unknown)
        return fn(node)
    def gen_unknown(self, node): raise Exception(f"No generator for {type(node).__name__}")
    def gen_Program(self, node): return '\n'.join(self.generate(s) for s in node.statements)
    def gen_LetStatement(self, node): return f"{self.indent()}{node.name} = {self.generate(node.expr)}"
    def gen_IfStatement(self, node):
        out = f"{self.indent()}if {self.generate(node.condition)}:\n"
        self.level += 1
        out += '\n'.join(self.generate(s) for s in node.if_body) + '\n'
        self.level -= 1
        if node.else_body:
            out += f"{self.indent()}else:\n"
            self.level += 1
            out += '\n'.join(self.generate(s) for s in node.else_body) + '\n'
            self.level -= 1
        return out.rstrip()
    def gen_WhileStatement(self, node):
        out = f"{self.indent()}while {self.generate(node.condition)}:\n"
        self.level += 1
        out += '\n'.join(self.generate(s) for s in node.body) + '\n'
        self.level -= 1
        return out.rstrip()
    def gen_FunctionDefinition(self, node):
        args = ', '.join(node.args)
        out = f"{self.indent()}def {node.name}({args}):\n"
        self.level += 1
        out += '\n'.join(self.generate(s) for s in node.body) + '\n' if node.body else self.indent() + "pass\n"
        self.level -= 1
        return out.rstrip()
    def gen_FunctionCall(self, node):
        args_code = ', '.join(self.generate(arg) for arg in node.args)
        return f"{node.name}({args_code})"
    def gen_ExpressionStatement(self, node): return f"{self.indent()}{self.generate(node.expr)}"
    def gen_BinaryOperation(self, node):
        ops = {
            'PLUS': '+', 'MINUS': '-', 'MULT': '*', 'DIV': '/',
            'LT': '<', 'GT': '>', 'EQ': '=='
        }
        return f"({self.generate(node.left)} {ops[node.operator]} {self.generate(node.right)})"
    def gen_Number(self, node): return str(node.value)
    def gen_Variable(self, node): return node.name
    def gen_ReturnStatement(self, node):
        return f"{self.indent()}return {self.generate(node.expr)}"
    def gen_PrintStatement(self, node):
        return f"{self.indent()}print({self.generate(node.expr)})"
    def gen_AssignStatement(self, node):
        return f"{self.indent()}{node.name} = {self.generate(node.expr)}"
    def gen_StringLiteral(self, node):
        return f'"{node.value}"'

#--interpreter----
class Interpreter:
    def __init__(self):
        self.env = {}      # variable storage
        self.output = []   # collect printed outputs
        self.functions={}

    def interpret(self, node):
        method_name = f'visit_{type(node).__name__}'
        method = getattr(self, method_name, self.generic_visit)
        return method(node)

    def generic_visit(self, node):
        raise Exception(f'No visit_{type(node).__name__} method')

    def visit_FunctionDefinition(self, node):
        # function ko env me save kar lo
        self.functions[node.name] = node
    
    def visit_FunctionCall(self, node):
        if node.name not in self.functions:
            raise Exception(f"Function '{node.name}' not declared.")
        func = self.functions[node.name]
        old_env = self.env.copy()
        for name, val in zip(func.args, [self.interpret(a) for a in node.args]):
            self.env[name] = val
            
        try:
            for stmt in func.body:
                self.interpret(stmt)
        except ReturnSignal as r:
            self.env = old_env
            return r.value
        self.env = old_env

    def visit_ExpressionStatement(self, node):
        # evaluate and discard (useful for bare function calls, etc.)
        return self.interpret(node.expr)


    def visit_Program(self, node):
        for stmt in node.statements:
            self.interpret(stmt)

    def visit_ReturnStatement(self, node):
        # return value nikal lo
        value = self.interpret(node.expr)
        # return propagate karo
        raise ReturnSignal(value)

    def visit_Variable(self, node):
        if node.name in self.env:
            return self.env[node.name]
        elif node.name in self.functions:
            return self.functions[node.name]  # optional, if you want referencing function objects
        else:
            raise Exception(f"Variable '{node.name}' not declared.")


    # ---- Statements ----

    def visit_LetStatement(self, node):
        value = self.interpret(node.expr)
        self.env[node.name] = value
        return value   # fix

    def visit_AssignStatement(self, node):
        value = self.interpret(node.expr)
        self.env[node.name] = value
        return value   # fix


    def visit_PrintStatement(self, node):
        value = self.interpret(node.expr)
        self.output.append(value)
    
    def visit_WhileStatement(self, node):
        while self.interpret(node.condition):
            for stmt in node.body:
                self.interpret(stmt)
    def visit_IfStatement(self, node):
        if self.interpret(node.condition):
            for stmt in node.if_body:
                self.interpret(stmt)
        elif node.else_body:
            for stmt in node.else_body:
                self.interpret(stmt)
    def visit_StringLiteral(self, node):
        return node.value

    # ---- Expressions ----
    def visit_BinaryOperation(self, node):
        left = self.interpret(node.left)
        right = self.interpret(node.right)
        if node.operator == 'PLUS':
            return left + right
        elif node.operator == 'MINUS':
                return left - right
        elif node.operator == 'MULT':
            return left * right
        elif node.operator == 'DIV':
            return left / right
        elif node.operator == 'EQ':
            return left == right
        elif node.operator == 'LT':
            return left < right
        elif node.operator == 'GT':
            return left > right
        else:
            raise Exception(f"Unknown operator: {node.operator}")


    def visit_Number(self, node):
        return node.value

class ReturnSignal(Exception):
    def __init__(self, value):
        self.value = value

#Compile Function
def compile_dotdash(source):
    tokens = Lexer(source).tokenize()
    ast = Parser(tokens).parse()
    semantic_analyzer = SemanticAnalyzer()
    semantic_analyzer.analyze(ast)  # Perform semantic analysis
    return CodeGenerator().generate(ast)

def run_dotdash(source):
    tokens = Lexer(source).tokenize()
    ast = Parser(tokens).parse()
    semantic_analyzer = SemanticAnalyzer()
    semantic_analyzer.analyze(ast)

    interpreter = Interpreter()
    interpreter.interpret(ast)
    return interpreter.output

if __name__ == "__main__":
    print("--------------------------------------------------------------------")
    print("Enter your DotDashLang code (type END on a new line to finish):")
    print("--------------------------------------------------------------------")
    lines = []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line)
    dotdash_code = "\n".join(lines)

    try:
        # Python code conversion
        py_output = compile_dotdash(dotdash_code)
        print("\nPython Code Conversion:")
        print("--------------------------------------------------------------------")
        print(py_output)

        # DotDash execution
        print("\nDotDash Execution Output:")
        print("--------------------------------------------------------------------")
        outputs = run_dotdash(dotdash_code)
        for o in outputs:
            print(o)

    except Exception as e:
        print(f"\nCompilation/Execution Error: {e}")
