"""
╔══════════════════════════════════════════════════════════════════╗
║         DotDashLang Compiler + AI Syntax Error Predictor         ║
║                                                                  ║
║  Stages:                                                         ║
║   [AI]  → Syntax Error Predictor (LSTM)                          ║
║   [1]   → Lexer (DFA-based tokenizer)                            ║
║   [2]   → Parser (Recursive Descent → AST)                       ║
║   [3]   → Semantic Analyzer                                       ║
║   [4]   → Code Generator (→ Python)                              ║
║   [5]   → Interpreter (direct execution)                         ║
╚══════════════════════════════════════════════════════════════════╝

HOW TO USE:
  First run:   python compiler.py --train
               → Trains the AI model and saves 'syntax_model.pt'
  Normal run:  python compiler.py
               → Loads the saved model, runs AI check, then compiles
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter

# ══════════════════════════════════════════════════════════════════
#  AI MODULE  —  Syntax Error Predictor (LSTM)
# ══════════════════════════════════════════════════════════════════

AI_TRAINING_DATA = [
    # ── Correct examples (label = 1) ──────────────────────────
    (".- x ./ 5", 1),
    (".- x ./ 5 .+ x", 1),
    (".- s ./ \"hello\"", 1),
    (".- s ./ \"hello\" .+ s", 1),
    (".- a ./ 1", 1),
    (".- z ./ 99 .+ z", 1),
    (".- msg ./ \"hi\" .+ msg", 1),
    (".- y ./ 10 .+ x", 1),
    ("..- x .: 3 .- z ./ 1 ..: ", 1),
    ("..-- i ./ 1 ..-- i .: 5 .- i ./ i .+. 1 ..: ", 1),
    ("...- sum[a,b] .- result ./ a .+. b -.- result ..: ", 1),
    (".- a ./ 2 .- b ./ 3 .+ a .+. b", 1),
    ("..- x ./ 5 .= x .+ x ..: ", 1),
    (".- n ./ 100 ..-- n .: 0 .- n ./ n .-. 1 ..: ", 1),
    ("...- greet[] .+ \"hi\" ..: greet[]", 1),
    (".- a ./ 1 .- b ./ 2 .- c ./ a .+. b .+ c", 1),
    (".- x ./ 5 .- y ./ x .+. 3 .+ y", 1),
    ("...- add[a,b] -.- a .+. b ..: add[2,3]", 1),
    (".- i ./ 0 ..-- i .: 10 .- i ./ i .+. 1 ..: .+ i", 1),
    (".- x ./ 1 ..- x .: 0 .+ x ..: ", 1),
    (".- b ./ 20", 1),
    (".- name ./ \"ali\"", 1),
    (".- total ./ 50", 1),
    (".- flag ./ 0", 1),
    (".- val ./ 7", 1),

    # ── Error examples (label = 0) ─────────────────────────────
    ("x ./ 5", 0),
    ("s ./ \"hello\"", 0),
    (".+. 5", 0),
    ("d ./ d .+. 1", 0),
    ("..- \"abc\" .+ x ..: ", 0),
    ("add[]", 0),
    (".- c ./ 10 .- c ./ 11", 0),
    ("-.- result", 0),
    (".+ x", 0),
    ("..-- x .: 0 .- x ./ 1", 0),
    ("..- x .: 0 .- y ./ 1", 0),
    (".- ./ 5", 0),
    ("..: ", 0),
    ("..-- ..: ", 0),
    ("...- [] .+ hi ..: ", 0),
    (".- x ./ .+. 3", 0),
    (".- s ./ \"hello\" .- x ./ 5 .- r ./ s .+. x", 0),
    ("..-- x .: 0", 0),
]


# ── Tokenizer ──────────────────────────────────────────────────────
class AITokenizer:
    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(self):
        self.token2idx = {}
        self.vocab_size = 0

    def tokenize(self, code: str) -> list:
        return code.split()

    def build_vocab(self, snippets: list):
        counter = Counter()
        for code in snippets:
            counter.update(self.tokenize(code))
        vocab = [self.PAD, self.UNK] + [t for t, _ in counter.most_common()]
        self.token2idx = {t: i for i, t in enumerate(vocab)}
        self.vocab_size = len(vocab)

    def encode(self, code: str, max_len: int = 30) -> list:
        ids = [self.token2idx.get(t, 1) for t in self.tokenize(code)]
        ids = ids[:max_len] + [0] * max(0, max_len - len(ids))
        return ids


# ── Dataset ────────────────────────────────────────────────────────
class SyntaxDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=30):
        self.samples = [
            (torch.tensor(tokenizer.encode(code, max_len), dtype=torch.long),
             torch.tensor(label, dtype=torch.float))
            for code, label in data
        ]

    def __len__(self): return len(self.samples)
    def __getitem__(self, i): return self.samples[i]


# ── LSTM Model (Stronger — 2 layers, bigger dims) ──────────────────
class SyntaxLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm       = nn.LSTM(embed_dim, hidden_dim,
                                  num_layers=2,
                                  batch_first=True,
                                  dropout=0.3)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        emb = self.embedding(x)
        _, (h, _) = self.lstm(emb)
        return self.classifier(h[-1]).squeeze(1)


# ── Training ───────────────────────────────────────────────────────
def ai_train(model, dataloader, epochs=200, lr=0.0005):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    model.train()
    print("\n  [AI Training] Starting...")
    for epoch in range(1, epochs + 1):
        total_loss, correct, total = 0.0, 0, 0
        for ids, labels in dataloader:
            optimizer.zero_grad()
            out  = model(ids)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct    += ((out >= 0.5).float() == labels).sum().item()
            total      += labels.size(0)
        if epoch % 20 == 0:
            print(f"  [AI Training] Epoch {epoch:3d}/{epochs} | "
                  f"Loss: {total_loss:.4f} | Accuracy: {100*correct/total:.1f}%")
    print("  [AI Training] Complete — model saved as 'syntax_model.pt'\n")


# ── Save / Load ────────────────────────────────────────────────────
MODEL_PATH = "syntax_model.pt"

def ai_save(model, tokenizer):
    torch.save({
        "state":      model.state_dict(),
        "vocab":      tokenizer.token2idx,
        "vocab_size": tokenizer.vocab_size,
    }, MODEL_PATH)

def ai_load():
    if not os.path.exists(MODEL_PATH):
        return None, None
    ckpt      = torch.load(MODEL_PATH, weights_only=True)
    tokenizer = AITokenizer()
    tokenizer.token2idx  = ckpt["vocab"]
    tokenizer.vocab_size = ckpt["vocab_size"]
    model = SyntaxLSTM(tokenizer.vocab_size)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, tokenizer


# ── Predict ────────────────────────────────────────────────────────
def ai_predict(source: str, model, tokenizer, threshold=0.5) -> dict:
    model.eval()
    with torch.no_grad():
        ids    = tokenizer.encode(source, max_len=30)
        tensor = torch.tensor([ids], dtype=torch.long)
        score  = model(tensor).item()

    passed  = score >= threshold
    verdict = "✅  Correct (AI pre-check passed)" if passed else \
              "⚠️   Syntax Error Predicted by AI"
    return {
        "verdict":    verdict,
        "confidence": f"{score * 100:.1f}%",
        "score":      score,
        "passed":     passed,
    }


# ── Train & Save ───────────────────────────────────────────────────
def ai_train_and_save():
    print("=" * 66)
    print("  DotDashLang — AI Syntax Predictor: TRAINING MODE")
    print("=" * 66)

    tokenizer = AITokenizer()
    tokenizer.build_vocab([c for c, _ in AI_TRAINING_DATA])
    print(f"  [AI] Vocabulary size: {tokenizer.vocab_size} tokens")

    dataset    = SyntaxDataset(AI_TRAINING_DATA, tokenizer)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)  # batch=4

    model = SyntaxLSTM(tokenizer.vocab_size)
    ai_train(model, dataloader, epochs=200, lr=0.0005)             # 200 epochs
    ai_save(model, tokenizer)

    print("  [AI] Evaluation on training data:")
    print("  " + "-" * 62)
    model.eval()
    correct = 0
    with torch.no_grad():
        for code, label in AI_TRAINING_DATA:
            result = ai_predict(code, model, tokenizer)
            pred   = 1 if result["passed"] else 0
            mark   = "✓" if pred == label else "✗"
            correct += (pred == label)
            disp = (code[:46] + "...") if len(code) > 46 else code
            print(f"  {mark}  {disp:<49} → {result['confidence']}")
    acc = 100 * correct / len(AI_TRAINING_DATA)
    print("  " + "-" * 62)
    print(f"  Accuracy: {correct}/{len(AI_TRAINING_DATA)} = {acc:.1f}%")
    print("=" * 66)
    print("\n  Model saved! Run without --train to use the compiler.\n")


# ══════════════════════════════════════════════════════════════════
#  COMPILER
# ══════════════════════════════════════════════════════════════════

class Token:
    def __init__(self, kind, value):
        self.kind  = kind
        self.value = value
    def __repr__(self):
        return f"{self.kind}({self.value})"


# ── Lexer ──────────────────────────────────────────────────────────
class Lexer:
    def __init__(self, text):
        self.text         = text
        self.pos          = 0
        self.current_char = text[0] if text else None

    def advance(self):
        self.pos         += 1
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
                if ch == ',': return Token('COMMA',  ch)
            raise Exception(f"Unknown character: {self.current_char}")
        return Token('EOF', None)

    def dotdash_token(self):
        seq = ''
        while self.current_char is not None and self.current_char in ['.', '-', ':', '+', '/', '=']:
            seq += self.current_char
            self.advance()

        if dfa_let(seq):      return Token('LET',      seq)
        if dfa_if(seq):       return Token('IF',       seq)
        if dfa_else(seq):     return Token('ELSE',     seq)
        if dfa_while(seq):    return Token('WHILE',    seq)
        if dfa_func(seq):     return Token('FUNCTION', seq)
        if dfa_return(seq):   return Token('RETURN',   seq)
        if dfa_plus(seq):     return Token('PLUS',     seq)
        if dfa_minus(seq):    return Token('MINUS',    seq)
        if dfa_mult(seq):     return Token('MULT',     seq)
        if dfa_div(seq):      return Token('DIV',      seq)
        if dfa_assign(seq):   return Token('ASSIGN',   seq)
        if dfa_lt(seq):       return Token('LT',       seq)
        if dfa_gt(seq):       return Token('GT',       seq)
        if dfa_eq(seq):       return Token('EQ',       seq)
        if dfa_print(seq):    return Token('PRINT',    seq)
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

    def string(self):
        self.advance()
        result = ''
        while self.current_char is not None and self.current_char != '"':
            result += self.current_char
            self.advance()
        if self.current_char != '"':
            raise Exception("Unterminated string literal")
        self.advance()
        return Token('STRING', result)

    def tokenize(self):
        tokens = []
        while True:
            tok = self.get_next_token()
            if tok.kind == 'EOF':     break
            if tok.kind == 'NEWLINE': continue
            tokens.append(tok)
        return tokens


# ── DFA Functions ──────────────────────────────────────────────────
def dfa_let(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '-': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_if(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '.': state = 's2'
        elif state == 's2'    and ch == '-': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_else(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '-': state = 's1'
        elif state == 's1'    and ch == '.': state = 's2'
        elif state == 's2'    and ch == '.': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_while(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '-': state = 's2'
        elif state == 's2'    and ch == '-': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_func(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '.': state = 's2'
        elif state == 's2'    and ch == '.': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_return(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '-': state = 's1'
        elif state == 's1'    and ch == '.': state = 's2'
        elif state == 's2'    and ch == '-': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_plus(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '+': state = 's2'
        elif state == 's2'    and ch == '.': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_minus(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '-': state = 's2'
        elif state == 's2'    and ch == '.': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_mult(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '.': state = 's2'
        elif state == 's2'    and ch == '+': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_div(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '.': state = 's2'
        elif state == 's2'    and ch == '=': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_assign(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '/': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_lt(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == ':': state = 's1'
        elif state == 's1'    and ch == '.': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_gt(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == ':': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_eq(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '=': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_print(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '+': state = 'accept'
        else: return False
    return state == 'accept'

def dfa_blockend(seq):
    state = 'start'
    for ch in seq:
        if   state == 'start' and ch == '.': state = 's1'
        elif state == 's1'    and ch == '.': state = 's2'
        elif state == 's2'    and ch == ':': state = 'accept'
        else: return False
    return state == 'accept'


# ── AST Nodes ──────────────────────────────────────────────────────
class ASTNode: pass

class Program(ASTNode):
    def __init__(self, statements): self.statements = statements

class LetStatement(ASTNode):
    def __init__(self, name, expr): self.name = name; self.expr = expr

class IfStatement(ASTNode):
    def __init__(self, condition, if_body, else_body=None):
        self.condition = condition; self.if_body = if_body; self.else_body = else_body

class WhileStatement(ASTNode):
    def __init__(self, condition, body): self.condition = condition; self.body = body

class FunctionDefinition(ASTNode):
    def __init__(self, name, body, args=None):
        self.name = name; self.body = body; self.args = args or []

class ExpressionStatement(ASTNode):
    def __init__(self, expr): self.expr = expr

class BinaryOperation(ASTNode):
    def __init__(self, left, operator, right):
        self.left = left; self.operator = operator; self.right = right

class Number(ASTNode):
    def __init__(self, value): self.value = value

class Variable(ASTNode):
    def __init__(self, name): self.name = name

class ReturnStatement(ASTNode):
    def __init__(self, expr): self.expr = expr

class PrintStatement(ASTNode):
    def __init__(self, expr): self.expr = expr

class AssignStatement(ASTNode):
    def __init__(self, name, expr): self.name = name; self.expr = expr

class FunctionCall(ASTNode):
    def __init__(self, name, args): self.name = name; self.args = args

class StringLiteral(ASTNode):
    def __init__(self, value): self.value = value


# ── Parser ─────────────────────────────────────────────────────────
class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos    = 0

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
        tok       = self.current()
        next_kind = self.tokens[self.pos + 1].kind if self.pos + 1 < len(self.tokens) else 'EOF'

        if tok.kind == 'LET':      return self.let()
        if tok.kind == 'IF':       return self.if_stmt()
        if tok.kind == 'WHILE':    return self.while_stmt()
        if tok.kind == 'FUNCTION': return self.func()
        if tok.kind == 'RETURN':   return self.return_stmt()
        if tok.kind == 'PRINT':    return self.print_stmt()
        if tok.kind == 'ID' and next_kind == 'ASSIGN': return self.reassignment()
        if tok.kind == 'BLOCKEND':
            raise Exception("Unexpected BLOCKEND found outside/between any block")
        return ExpressionStatement(self.expr())

    def return_stmt(self):
        self.eat('RETURN')
        return ReturnStatement(self.expr())

    def let(self):
        self.eat('LET')
        name = self.eat('ID').value
        self.eat('ASSIGN')
        return LetStatement(name, self.expr())

    def if_stmt(self):
        self.eat('IF')
        cond    = self.expr()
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
        return FunctionDefinition(name, body, args)

    def print_stmt(self):
        self.eat('PRINT')
        return PrintStatement(self.expr())

    def reassignment(self):
        name = self.eat('ID').value
        self.eat('ASSIGN')
        return AssignStatement(name, self.expr())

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
        raise Exception(f"Unexpected token in expression: {tok.kind}({tok.value})")


# ── Semantic Analyzer ──────────────────────────────────────────────
class SemanticAnalyzer:
    def __init__(self):
        self.symbol_table = {}
        self.in_function  = False

    def analyze(self, node):
        fn = getattr(self, f'analyze_{type(node).__name__}', self.analyze_unknown)
        return fn(node)

    def analyze_unknown(self, node):
        raise Exception(f"No semantic analysis for {type(node).__name__}")

    def analyze_Program(self, node):
        for stmt in node.statements: self.analyze(stmt)

    def analyze_LetStatement(self, node):
        if node.name in self.symbol_table:
            raise Exception(f"Variable '{node.name}' already declared.")
        t = self.analyze(node.expr)
        self.symbol_table[node.name] = t
        return t

    def analyze_IfStatement(self, node):
        if self.analyze(node.condition) != "bool":
            raise Exception("Condition in IF must be boolean.")
        for s in node.if_body:  self.analyze(s)
        if node.else_body:
            for s in node.else_body: self.analyze(s)

    def analyze_WhileStatement(self, node):
        if self.analyze(node.condition) != "bool":
            raise Exception("Condition in WHILE must be boolean.")
        for s in node.body: self.analyze(s)

    def analyze_FunctionDefinition(self, node):
        if node.name in self.symbol_table:
            raise Exception(f"Function '{node.name}' already declared.")
        self.symbol_table[node.name] = {"kind": "function", "return": None}
        saved_table, saved_fn = self.symbol_table.copy(), self.in_function
        self.in_function = True
        for arg in getattr(node, 'args', []):
            self.symbol_table[arg] = 'number'
        ret = None
        for stmt in node.body:
            t = self.analyze(stmt)
            if isinstance(stmt, ReturnStatement): ret = t
        self.symbol_table[node.name]["return"] = ret or "unknown"
        self.symbol_table, self.in_function = saved_table, saved_fn
        return "function"

    def analyze_ExpressionStatement(self, node): return self.analyze(node.expr)

    def analyze_BinaryOperation(self, node):
        lt = self.analyze(node.left)
        rt = self.analyze(node.right)
        if node.operator in ("PLUS", "MINUS", "MULT", "DIV"):
            if lt == "number" and rt == "number": return "number"
            if node.operator == "PLUS" and lt == "string" and rt == "string": return "string"
            raise Exception(f"Type error: {node.operator} not supported for {lt} and {rt}")
        if node.operator in ("LT", "GT", "EQ"):
            if lt != rt: raise Exception(f"Type error: cannot compare {lt} with {rt}")
            return "bool"

    def analyze_Number(self, node):        return "number"
    def analyze_StringLiteral(self, node): return "string"

    def analyze_Variable(self, node):
        if node.name not in self.symbol_table:
            raise Exception(f"Variable '{node.name}' not declared.")
        return self.symbol_table[node.name]

    def analyze_ReturnStatement(self, node):
        if not self.in_function:
            raise Exception("Error: RETURN can only be used inside a function")
        return self.analyze(node.expr)

    def analyze_PrintStatement(self, node): return self.analyze(node.expr)

    def analyze_AssignStatement(self, node):
        et = self.analyze(node.expr)
        if node.name not in self.symbol_table:
            raise Exception(f"Variable '{node.name}' not declared.")
        vt = self.symbol_table[node.name]
        if et != vt:
            raise Exception(f"Type mismatch in assignment to '{node.name}' (expected {vt}, got {et}).")
        return vt

    def analyze_FunctionCall(self, node):
        if node.name not in self.symbol_table:
            raise Exception(f"Function '{node.name}' not declared.")
        entry = self.symbol_table[node.name]
        if isinstance(entry, dict) and entry["kind"] == "function":
            for arg in node.args: self.analyze(arg)
            return entry["return"] or "unknown"
        raise Exception(f"'{node.name}' is not a function.")


# ── Code Generator ─────────────────────────────────────────────────
class CodeGenerator:
    def __init__(self): self.level = 0
    def indent(self): return '    ' * self.level

    def generate(self, node):
        fn = getattr(self, f'gen_{type(node).__name__}', self.gen_unknown)
        return fn(node)

    def gen_unknown(self, node): raise Exception(f"No generator for {type(node).__name__}")

    def gen_Program(self, node):
        return '\n'.join(self.generate(s) for s in node.statements)

    def gen_LetStatement(self, node):
        return f"{self.indent()}{node.name} = {self.generate(node.expr)}"

    def gen_IfStatement(self, node):
        out  = f"{self.indent()}if {self.generate(node.condition)}:\n"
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
        out  = f"{self.indent()}while {self.generate(node.condition)}:\n"
        self.level += 1
        out += '\n'.join(self.generate(s) for s in node.body) + '\n'
        self.level -= 1
        return out.rstrip()

    def gen_FunctionDefinition(self, node):
        args = ', '.join(node.args)
        out  = f"{self.indent()}def {node.name}({args}):\n"
        self.level += 1
        out += ('\n'.join(self.generate(s) for s in node.body) + '\n') if node.body \
               else self.indent() + "pass\n"
        self.level -= 1
        return out.rstrip()

    def gen_FunctionCall(self, node):
        args = ', '.join(self.generate(a) for a in node.args)
        return f"{node.name}({args})"

    def gen_ExpressionStatement(self, node):
        return f"{self.indent()}{self.generate(node.expr)}"

    def gen_BinaryOperation(self, node):
        ops = {'PLUS':'+','MINUS':'-','MULT':'*','DIV':'/','LT':'<','GT':'>','EQ':'=='}
        return f"({self.generate(node.left)} {ops[node.operator]} {self.generate(node.right)})"

    def gen_Number(self, node):        return str(node.value)
    def gen_Variable(self, node):      return node.name
    def gen_StringLiteral(self, node): return f'"{node.value}"'

    def gen_ReturnStatement(self, node):
        return f"{self.indent()}return {self.generate(node.expr)}"

    def gen_PrintStatement(self, node):
        return f"{self.indent()}print({self.generate(node.expr)})"

    def gen_AssignStatement(self, node):
        return f"{self.indent()}{node.name} = {self.generate(node.expr)}"


# ── Interpreter ────────────────────────────────────────────────────
class ReturnSignal(Exception):
    def __init__(self, value): self.value = value

class Interpreter:
    def __init__(self):
        self.env       = {}
        self.functions = {}
        self.output    = []

    def interpret(self, node):
        method = getattr(self, f'visit_{type(node).__name__}', self.generic_visit)
        return method(node)

    def generic_visit(self, node):
        raise Exception(f'No visit_{type(node).__name__} method')

    def visit_Program(self, node):
        for stmt in node.statements: self.interpret(stmt)

    def visit_LetStatement(self, node):
        v = self.interpret(node.expr); self.env[node.name] = v; return v

    def visit_AssignStatement(self, node):
        v = self.interpret(node.expr); self.env[node.name] = v; return v

    def visit_PrintStatement(self, node):
        self.output.append(self.interpret(node.expr))

    def visit_IfStatement(self, node):
        if self.interpret(node.condition):
            for s in node.if_body:  self.interpret(s)
        elif node.else_body:
            for s in node.else_body: self.interpret(s)

    def visit_WhileStatement(self, node):
        while self.interpret(node.condition):
            for s in node.body: self.interpret(s)

    def visit_FunctionDefinition(self, node):
        self.functions[node.name] = node

    def visit_FunctionCall(self, node):
        if node.name not in self.functions:
            raise Exception(f"Function '{node.name}' not declared.")
        func    = self.functions[node.name]
        old_env = self.env.copy()
        for name, val in zip(func.args, [self.interpret(a) for a in node.args]):
            self.env[name] = val
        try:
            for stmt in func.body: self.interpret(stmt)
        except ReturnSignal as r:
            self.env = old_env; return r.value
        self.env = old_env

    def visit_ExpressionStatement(self, node):
        return self.interpret(node.expr)

    def visit_ReturnStatement(self, node):
        raise ReturnSignal(self.interpret(node.expr))

    def visit_Variable(self, node):
        if node.name in self.env:       return self.env[node.name]
        if node.name in self.functions: return self.functions[node.name]
        raise Exception(f"Variable '{node.name}' not declared.")

    def visit_BinaryOperation(self, node):
        l, r = self.interpret(node.left), self.interpret(node.right)
        return {
            'PLUS':  lambda: l + r,
            'MINUS': lambda: l - r,
            'MULT':  lambda: l * r,
            'DIV':   lambda: l / r,
            'EQ':    lambda: l == r,
            'LT':    lambda: l < r,
            'GT':    lambda: l > r,
        }[node.operator]()

    def visit_Number(self, node):        return node.value
    def visit_StringLiteral(self, node): return node.value


# ══════════════════════════════════════════════════════════════════
#  COMPILER PIPELINE
# ══════════════════════════════════════════════════════════════════

def compile_dotdash(source):
    tokens = Lexer(source).tokenize()
    ast    = Parser(tokens).parse()
    SemanticAnalyzer().analyze(ast)
    return CodeGenerator().generate(ast)

def run_dotdash(source):
    tokens      = Lexer(source).tokenize()
    ast         = Parser(tokens).parse()
    SemanticAnalyzer().analyze(ast)
    interp      = Interpreter()
    interp.interpret(ast)
    return interp.output

def run_with_ai(source, ai_model, ai_tokenizer):
    SEP = "─" * 66

    print(SEP)
    print("  [AI]  Syntax Error Predictor")
    print(SEP)

    result = ai_predict(source, ai_model, ai_tokenizer)
    print(f"  Verdict    : {result['verdict']}")
    print(f"  Confidence : {result['confidence']}")
    print(f"  Raw Score  : {result['score']:.4f}  "
          f"(≥ 0.50 = Correct | < 0.50 = Error)")

    compiler_error = None

    try:
        print(f"\n{SEP}")
        print("  [1-3]  Lexer → Parser → Semantic Analyzer")
        print(SEP)

        py_output = compile_dotdash(source)

        print(f"\n{SEP}")
        print("  [4]  Generated Python Code")
        print(SEP)
        for line in py_output.splitlines():
            print(f"  {line}")

        print(f"\n{SEP}")
        print("  [5]  Interpreter Output")
        print(SEP)
        outputs = run_dotdash(source)
        if outputs:
            for o in outputs: print(f"  {o}")
        else:
            print("  (no print statements)")

    except Exception as e:
        compiler_error = str(e)
        print(f"\n  ❌  Compiler Error: {compiler_error}")

    print(f"\n{SEP}")
    print("  [AI vs Compiler]  Agreement Check")
    print(SEP)

    ai_said_correct  = result["passed"]
    compiler_ok      = compiler_error is None

    if ai_said_correct and compiler_ok:
        print("  ✅  Both AI and Compiler agree: Code is CORRECT")
    elif not ai_said_correct and not compiler_ok:
        print("  ✅  Both AI and Compiler agree: Code has ERRORS")
        print(f"  ℹ️   Compiler says: {compiler_error}")
    elif ai_said_correct and not compiler_ok:
        print("  ⚠️   AI predicted Correct — but Compiler found an error")
        print(f"  ℹ️   Compiler says: {compiler_error}")
        print("  💡  Tip: Add this case to AI_TRAINING_DATA to improve accuracy")
    else:
        print("  ⚠️   AI predicted Error — but Compiler accepted the code")
        print("  💡  Tip: Add this case to AI_TRAINING_DATA to improve accuracy")

    print(SEP)


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    if "--train" in sys.argv:
        ai_train_and_save()
        sys.exit(0)

    print("=" * 66)
    print("  DotDashLang Compiler  +  AI Syntax Error Predictor")
    print("=" * 66)

    ai_model, ai_tokenizer = ai_load()
    if ai_model is None:
        print("\n  ⚠️   No trained model found ('syntax_model.pt' missing).")
        print("  Run:  python compiler.py --train   to train first.\n")
        print("  Continuing WITHOUT AI check...\n")
        use_ai = False
    else:
        print(f"  ✅  AI model loaded from '{MODEL_PATH}'")
        use_ai = True

    print("\n" + "─" * 66)
    print("  Enter DotDashLang code (type END on a new line to finish):")
    print("─" * 66)
    lines = []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line)
    source = "\n".join(lines)

    print()

    if use_ai:
        run_with_ai(source, ai_model, ai_tokenizer)
    else:
        try:
            py_out = compile_dotdash(source)
            print("\nPython Code Conversion:")
            print("─" * 66)
            print(py_out)
            print("\nDotDash Execution Output:")
            print("─" * 66)
            for o in run_dotdash(source):
                print(o)
        except Exception as e:
            print(f"\nCompilation/Execution Error: {e}")
