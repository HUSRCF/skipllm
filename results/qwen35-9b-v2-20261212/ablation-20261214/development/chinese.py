"""Ape210K original training split. Recompute each operation as a bounded rational."""
import ast, re, operator
from fractions import Fraction
import pyarrow.parquet as pq
OPS={ast.Add:('+',operator.add),ast.Sub:('-',operator.sub),ast.Mult:('×',operator.mul),ast.Div:('÷',operator.truediv)}
def render(v):
    s=str(v)
    if v<0 or v.denominator!=1:return '('+s+')'
    return s
def trace(eq):
    if not re.fullmatch(r'[0-9.+*/()\- ]{5,110}',eq):raise ValueError
    tree=ast.parse(eq.strip(),mode='eval').body
    out=[]
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) in (float,int):
            v=Fraction(str(n.value))
            if abs(v)>10**7 or v.denominator>10000:raise ValueError
            return v
        if not isinstance(n,ast.BinOp) or type(n.op) not in OPS:raise ValueError
        a,b=visit(n.left),visit(n.right)
        sign,op=OPS[type(n.op)];v=op(a,b)
        if abs(v)>10**8 or v.denominator>10000:raise ValueError
        line=f'{render(a)} {sign} {render(b)} = {v}'
        if line not in out:out.append(line)
        return v
    return visit(tree),out
def build(path,keyed):
    rows=pq.read_table(path,columns=['id','question_chinese','question','result','equation']).to_pylist()
    rows.sort(key=lambda x:keyed(x['id']))
    accepted=[];templates=set()
    for r in rows:
        q=r['question_chinese'].strip()
        if not 45<=len(q)<=190 or len(re.findall('[一-龥]',q))<22 or not re.search('多少|几|求|[？?]',q):continue
        if re.search(r'[①②③④□_\[\]【】]|\(\s*\)|（\s*）|如图|下图|图中|看图|根据图|图所示|表中|下表|选择|选项|下列|图形|[ＡＢＣＤA-D][．、.:)]|https?://|\.{3}|保留|四舍五入|精确到|估算|至少需要|大约|约是|枪|炮|弹药|炸药|病毒|细菌|药物|农药|[\r\n]|\uFFFD',q):continue
        if not r['equation'].startswith('x=') or not r['question'].strip():continue
        eq=r['equation'][2:]
        if re.search(r'[\d.]+%',q) or len(re.findall(r'\d+(?:\.\d+)?',q))<3:continue
        try:
            v,steps=trace(eq)
            if v!=Fraction(r['result'].replace('_','')) or v<=0 or not 3<=len(steps)<=8:continue
        except (TypeError,ValueError,SyntaxError,ZeroDivisionError,OverflowError):continue
        # No silently introduced constants beyond common units and basic ratios.
        numbers=set(re.findall(r'\d+(?:\.\d+)?',q))
        if set(re.findall(r'\d+(?:\.\d+)?',eq))-numbers-{'1','2','3','4','5','7','10','12','24','60','100','1000'}:continue
        tmpl=re.sub(r'[\d.\s，。,.？?：:]+','#',q)
        if tmpl in templates:continue
        templates.add(tmpl)
        accepted.append(dict(id='patch:train:zh:'+keyed(r['id'])[:24],origin='ape-original-train:'+r['id'],
          domain='zh_math',subject='Ape',question=q,english=r['question'],equation=eq,answer=str(v),
          completion='\n'.join(steps)+f'\n#### {v}'))
        if len(accepted)>=18000:break
    return accepted
