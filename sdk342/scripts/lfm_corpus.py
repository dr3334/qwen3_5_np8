"""从两套公开训练语料和独立编写的短任务构造 256 条校准与 200 条留出题。只输出实验文件。"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

MODEL=Path('/qwen3_5_np8/models/LFM2.5-230M')
SOURCES={
    'zh':('https://raw.githubusercontent.com/ymcui/cmrc2018/master/squad-style-data/cmrc2018_train.json',
          '5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212'),
    'en':('https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json',
          '3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955')
}
BOS='<|startoftext|>'
END='<|im_end|>'
SEED=342816
SHORT={
    'zh':'''请打个招呼。|你好，很高兴见到你！
形容一下晴朗的早晨。|朝阳穿过树林，草叶上还挂着露珠。
一刻钟有多少分钟？|15分钟。
为什么影子有时很长？|太阳接近地平线时，光线照射的角度较小，物体的影子就会拉长。
把“我明天去书店”翻成英语。|I will go to the bookstore tomorrow.
水蒸气遇冷会怎样？|水蒸气会凝结成小水滴。
写一句简洁的会议提醒。|请大家下午三点准时到二楼会议室开会。
给我两个描写天气的成语。|风和日丽、春暖花开。
“迅速”的近义词是什么？|快速。
请改写成更礼貌的说法。把门关上。|麻烦您把门关上，谢谢。
指南针的作用是什么？|它利用地球的磁场指示方向。
如何让煮好的面条不粘在一起？|捞出后及时拌入少量油或酱汁，轻轻搅散。
鲸鱼用什么呼吸？|鲸鱼是哺乳动物，用肺呼吸。
香蕉成熟后一般是什么颜色？|黄色。
我只有一天整理房间，先做什么？|先按区域收集垃圾，再把需要保留的物品分类归位，最后清洁地面。
给读书小组想一个名字。|书页之间
烤箱和冰箱有什么区别？|烤箱用来加热食物，冰箱用来低温保存食物。
请用一句话说明什么是节约用水。|节约用水就是在满足日常需求的同时减少浪费。
月亮为什么看起来发亮？|月亮反射了太阳光。
怎样把一周的计划写清楚？|列出主要目标，为每项任务指定日期，再留出调整的时间。
找出句子里的动词。小猫跳上窗台。|跳。
把这句话改成问句。今天会下雨。|今天会下雨吗？
解释一下为什么要做笔记。|笔记能帮助整理思路、保留细节，便于日后复习。
一次出差要带什么？|建议带上证件、车票、换洗衣物、充电器和会议资料。''',
    'en':'''Say hello to a new coworker.|Hi, welcome to the team!
What makes a rainbow appear?|Sunlight is refracted, reflected and dispersed by droplets of water.
Write a short thank-you note for a gift.|Thank you for the thoughtful gift. It made my day.
Give a synonym for careful.|Cautious.
What is a compass for?|A compass helps you find directions using a magnetic field.
Explain evaporation in one sentence.|Evaporation is the process by which a liquid changes to a gas at its surface.
Suggest a name for a neighborhood bakery.|Morning Crust
Translate good evening into Chinese.|晚上好。
How many hours are there in two days?|48 hours.
Can penguins fly?|No. Penguins use their wings to swim.
What do leaves do for a plant?|They capture light and use it to make sugars through photosynthesis.
The sky is clear and| blue.
How can I organize my notes?|Group notes by topic, add dates and write a short summary after each meeting.
Rewrite in the past tense: I eat an apple.|I ate an apple.
What is the plural of child?|Children.
List two objects found in a classroom.|A desk and a pencil.'''
}
FACTS={
    'zh':'''中国的首都是哪里？|北京
意大利的首都是哪里？|罗马
澳大利亚的首都是哪里？|堪培拉
一年有几个月？|12
三角形有几条边？|3
一个小时有多少分钟？|60
一个星期有几天？|7
二氧化碳的化学式是什么？|CO2
地球的天然卫星叫什么？|月球
太阳系最大的行星是哪个？|木星
一米是多少厘米？|100
中国的国宝通常指哪种动物？|大熊猫
把 apple 翻译成中文。|苹果
写出“热”的反义词。|冷
一年中元旦是几月几日？|1月1日
哪个大洋面积最大？|太平洋
光在真空中和声音相比哪个更快？|光
汉字“林”由几个木组成？|2
我国古代哪位诗人被称为诗仙？|李白
表示金元素的化学符号是什么？|Au''',
    'en':'''What is the capital of Italy?|Rome
What is the capital of Canada?|Ottawa
What is the capital of Spain?|Madrid
What is the capital of Germany?|Berlin
What is the capital of England?|London
What is the capital of Australia?|Canberra
Which planet is known as the Red Planet?|Mars
Which planet is closest to the Sun?|Mercury
What is the chemical symbol for oxygen?|O
What is the chemical formula for water?|H2O
How many minutes are in a day?|1440
What color is a clear daytime sky?|blue
What is the largest ocean on Earth?|Pacific
Which gas do humans need to breathe to survive?|oxygen
How many sides does a hexagon have?|6
What is the opposite of north?|south
Which month follows March?|April
What language is primarily spoken in Brazil?|Portuguese
What is the largest land animal?|African elephant
What is the largest continent by area?|Asia'''
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def chat(q,previous=None):
    def turn(role,words):
        return f'<|im_start|>{role}\n{words}{END}\n'
    s=BOS
    if previous:
        s+=turn('user',previous[0])+turn('assistant',previous[1])
    return s+turn('user',q)+'<|im_start|>assistant\n'


def task_math(i,hold):
    x=3+i%9 if not hold else 11+i%13
    y=1+(i*7)%8
    if hold:
        expr,answer=[(f'{x} + {y}',x+y),(f'{x} - {y}',x-y),(f'{x} * {y}',x*y),
                     (f'{x*y} / {y}',x)][i%4]
        return (f'计算 {expr}，只给出数字。' if i//4%2 else f'What is {expr}? Give just the number.'),str(answer)
    patterns=[(f'盒中有{x}颗糖，放入{y}颗后有几颗？',x+y),
              (f'A square has sides of length {x}. What is its area?',x*x),
              (f'有{x}排椅子，每排{y}把，一共几把？',x*y),
              (f'What is {x+y} minus {y}?',x),
              (f'计算 ({x} + {y}) × 2。',(x+y)*2),
              (f'Share {x*y} cards equally among {y} people. How many per person?',x),
              (f'接着写一个数字。{x}，{x+3}，{x+6}，',x+9),
              (f'If a train travels {x*5} km each hour for {y} hours, how far does it travel in km?',x*y*5)]
    q,ans=patterns[i%8]
    return q,str(ans)


def task_code(i,hold):
    n=i+31 if hold else i+2
    if hold:
        return [(f'Output only the result of Python print(len("a{n}b")).','4'),
                (f'下面的 Python 输出什么？只给结果。print({n} % 7)',str(n%7)),
                (f'Return just the value of the key id from {{"item":"book","id":{n}}}.',str(n)),
                (f'只返回数组 [{n}, {n+4}, {n-1}] 的第二个元素。',str(n+4)),
                (f'What does print({n} // 3) output? Reply with digits only.',str(n//3)),
                (f'只输出这个 Python 表达式的值。sum([{n}, 1])',str(n+1))][i%6]
    return [(f'Write Python code to print the first {n} positive integers.',
             f'for i in range(1, {n+1}):\n    print(i)'),
            (f'用 JSON 表示姓名为小林、编号为{n}的用户。',f'{{"name":"小林","id":{n}}}'),
            (f'Write a SQL query for the first {n} orders by id.',f'SELECT * FROM orders ORDER BY id LIMIT {n};'),
            (f'把{n}和{n+1}写成一列 CSV，列名为 count。',f'count\n{n}\n{n+1}'),
            (f'Show a Python function that multiplies a number by {n}.',f'def scale(x):\n    return x * {n}'),
            (f'写一个返回整数 {n} 的 C++ 函数。',f'int value() {{ return {n}; }}')][i%6]


def extend_context(cal,pools,used,tok):
    """只在长文中加入同语言、独立训练文章，保留原题和答案。"""
    def enc(s):
        return tok.encode(s,add_special_tokens=False).ids
    limits=(1279,1535,1791,1919,2015,2047)
    changes=[]
    for i,r in enumerate(cal):
        if r['kind']!='long':
            continue
        lang=r['lang']
        target=limits[len(changes)%len(limits)]
        head,hint,question=r['text'].split('\n',2)
        body,*query=question.rsplit('\n',3)
        context=''
        extra=[]
        for article in pools[lang]:
            name=lang+':'+article['title']
            if name in used:
                continue
            text='\n'.join(p['context'].strip() for p in article['paragraphs'])
            if '<|' in text:
                continue
            context+=text+'\n'
            used.add(name)
            extra.append(name)
            if len(enc(context))>=target:
                break
        # 不拆特殊标记，也不在 UTF-8 多字节中间截断。
        ids=enc(context)
        for n in range(target-r['length']+8,target-r['length']-16,-1):
            addition=tok.decode(ids[:n])
            if '�' in addition:
                continue
            segments=[addition,body] if len(changes)%2==0 else [body,addition]
            updated='\n'.join([head,hint,*segments,*query])
            length=len(enc(updated+r['label']))
            if target-5<=length<=target:
                break
        else:
            raise ValueError('扩展校准长度不符')
        changes.append(dict(index=i,previous=r['length'],length=length,added_articles=extra))
        r.update(text=updated,length=length,prompt_sha256=sha(updated.encode()))
    if len(changes)!=len(cal)*3//16 or max(v['length'] for v in changes)<2042:
        raise ValueError('长校准覆盖不完整')
    return changes


def build(corpus,out,size=256,long_calibration=False):
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    def encode(text):
        return tok.encode(text,add_special_tokens=False).ids
    def count(text):
        return len(encode(text))
    rng=random.Random(SEED)
    used=set()
    all_rows=[[],[]]
    sources={}
    pools={}
    for lang,(url,h) in SOURCES.items():
        raw=(corpus/(lang+'.train.json')).read_bytes()
        if sha(raw)!=h:
            raise ValueError('请检查原始语料 SHA-256 '+lang+' '+sha(raw))
        articles=json.loads(raw)['data']
        sources[lang]=dict(url=url,sha256=h,articles=len(articles))
        rng.shuffle(articles)
        pools[lang]=articles

    def add(hold,kind,lang,text,answer,origin='authored',qid=None):
        sig=sha(text.encode())
        if sig in used:
            raise ValueError('重复输入 '+text[-100:])
        used.add(sig)
        length=count(text if hold else text+answer)
        if not 3<=length<=(490 if hold else 1023):
            raise ValueError('长度错误 '+str(length))
        all_rows[hold].append(dict(kind=kind,lang=lang,text=text,label=answer,origin=origin,
                                   source_id=qid,length=length,prompt_sha256=sig))

    # 每一篇文章仅使用一次。中英长段使用原文，问答答案必须实际出现在段落里。
    def take(hold,kind,lang,n,low,high):
        got=0
        zh=lang=='zh'
        for article in pools[lang]:
            marker=lang+':'+article['title']
            if marker in used:
                continue
            paragraphs=article['paragraphs']
            for j,p in enumerate(paragraphs):
                context=p['context'].strip()
                qs=[(q['question'].strip(),q['answers'][0]['text'].strip(),q['id']) for q in p['qas']
                    if q['answers'] and q['answers'][0]['text'].strip() in context and
                    0<len(q['answers'][0]['text'].strip())<= (18 if hold else 72)]
                if len(qs)<(2 if kind=='multi' else 1):
                    continue
                q,a,qid=qs[0]
                if kind=='long' and not zh and not hold:
                    k=j+1
                    while k<len(paragraphs) and count(context)<low-45:
                        context+='\n\n'+paragraphs[k]['context'].strip()
                        k+=1
                if '<|' in context or '<|' in q or not a:
                    continue
                hint='根据材料简答。' if zh else 'Answer briefly using the passage.'
                if hold:
                    hint='只返回原文中的答案。' if zh else 'Return only the answer span from the passage.'
                previous=None
                if kind=='multi':
                    if a==qs[1][1] or q==qs[1][0]:
                        continue
                    previous=(hint+'\n'+context+'\n'+qs[1][0],qs[1][1])
                    text=chat(q,previous)
                else:
                    text=chat(hint+'\n'+context+'\n'+q)
                length=count(text if hold else text+a)
                if low<=length<=high:
                    used.add(marker)
                    add(hold,kind,lang,text,a,marker,qid)
                    got+=1
                    break
            if got==n:
                return
        raise ValueError(f'语料不足 {hold} {kind} {lang} {got}/{n}')

    # 单独覆盖 1022t Prefill + 1t Decode 的上边界，给 ShortConv 历史预留两帧。
    (art,para,qa),=[(a,p,q) for a in pools['zh'] for p in a['paragraphs'] for q in p['qas']
                   if q['id']=='TRAIN_240_QUERY_2']
    prefix=chat('根据材料简答。\n'+para['context'].strip()+'\n'+qa['question'].strip())
    answer=qa['answers'][0]['text'].strip()
    if answer not in para['context'] or count(prefix+answer)!=1023:
        raise ValueError('1023 边界样本变化')
    marker='zh:'+art['title']
    used.add(marker)
    add(False,'long','zh',prefix,answer,marker,qa['id'])
    for lang in ('zh','en'):
        take(False,'long',lang,23 if lang=='zh' else 24,790,1023)
        take(False,'multi',lang,12,300 if lang=='zh' else 180,650)
        take(False,lang,lang,56 if lang=='zh' else 32,300 if lang=='zh' else 145,610 if lang=='zh' else 360)
        for line in SHORT[lang].splitlines():
            q,a=line.split('|')
            add(False,lang,lang,BOS+q if a.startswith(' ') else chat(q),a)
    for lang in ('zh','en'):
        take(True,'long',lang,16,345,485)
        take(True,'multi',lang,12,170,344)
        take(True,lang,lang,20,100,300)
        for line in FACTS[lang].splitlines():
            q,a=line.split('|')
            q+=('只给答案。' if lang=='zh' else ' Answer in as few words as possible.')
            add(True,lang,lang,chat(q),a)
    for hold in (False,True):
        for kind,n,fn in [('math',40 if hold else 32,task_math),('code',24,task_code)]:
            for i in range(n):
                q,a=fn(i,hold)
                add(hold,kind,'zh' if any('\u4e00'<=ch<='\u9fff' for ch in q) else 'en',chat(q),a)
    cal,ev=all_rows
    if len(cal)!=256 or len(ev)!=200:
        raise ValueError('数量错误')
    rng.shuffle(cal)
    rng.shuffle(ev)
    if size in (32,128):
        # 从同一次洗牌中按任务比例取前缀，确保 32 条包含在 128 条内。
        quota=Counter(r['kind'] for r in cal)
        left={k:v*size//len(cal) for k,v in quota.items()}
        subset=[]
        for i,r in enumerate(cal):
            if left[r['kind']]:
                subset.append((i,r))
                left[r['kind']]-=1
        cal=[r for _,r in subset]
        (out/'subset.json').write_text(json.dumps([i for i,_ in subset])+'\n')
    if len(cal)!=size:
        raise ValueError('分层抽样条数异常')
    if long_calibration:
        changes=extend_context(cal,pools,used,tok)
        (out/'extension.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2)+'\n')
    def overlap(key):
        return sorted(({r[key] for r in cal}&{r[key] for r in ev})-{'authored'})
    prompts,articles=overlap('prompt_sha256'),overlap('origin')
    if prompts or articles:
        raise ValueError('校准和留出样本存在重叠')
    def save(name,rows):
        text=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
        (out/name).write_text(text)
        return sha(text.encode())
    def stats(rows):
        ls=[r['length'] for r in rows]
        return dict(n=len(rows),kinds=Counter(r['kind'] for r in rows),authored=sum(r['origin']=='authored' for r in rows),
                    languages=Counter(r['lang'] for r in rows),min=min(ls),max=max(ls),tokens=sum(ls),
                    bands=Counter(next(str(v) for v in (32,128,256,512,768,1024,1536,2048) if x<=v) for x in ls))
    meta=dict(seed=SEED,tokenizer_sha256=sha((MODEL/'tokenizer.json').read_bytes()),sources=sources,
              calibration=stats(cal),evaluation=stats(ev),sha256={},
              prompt_overlap=len(prompts),article_overlap=len(articles))
    meta['sha256']['mix.jsonl']=save('mix.jsonl',[dict(text=r['text'],label=r['label']) for r in cal])
    meta['sha256']['mix-index.jsonl']=save('mix-index.jsonl',[{k:v for k,v in r.items() if k not in ('text','label')} for r in cal])
    for i,r in enumerate(ev):
        r.update(index=i,ids=encode(r['text']))
    meta['sha256']['eval.jsonl']=save('eval.jsonl',ev)
    lines=''.join(' '.join(map(str,r['ids']))+'\n' for r in ev)
    (out/'eval.ids').write_text(lines)
    meta['sha256']['eval.ids']=sha(lines.encode())
    (out/'corpus.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(meta,ensure_ascii=False,indent=2))


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('corpus',type=Path)
    args.add_argument('out',type=Path)
    args.add_argument('--size',choices=(32,128,256),type=int,default=256)
    args.add_argument('--long-calibration',action='store_true')
    opts=args.parse_args()
    build(opts.corpus,opts.out,opts.size,opts.long_calibration)
