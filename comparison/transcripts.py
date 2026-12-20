"""CPU/NPU agreement on historical public clips. CPU is not a human reference."""
import json
from pathlib import Path
import re
import statistics
import unicodedata


def normalize(text):
    chars = unicodedata.normalize('NFC',text).casefold()
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c
                            for c in chars).split())


def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        prev=row
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(x!=y)))
    return row[-1]


def rates(a,b):
    if not a.split():
        raise ValueError('empty reference')
    return dict(word=distance(a.split(),b.split())/len(a.split()),character=distance(a,b)/len(a))


def timed(path):
    rows=re.findall(r'transcribed ([0-9.]+)s audio in ([0-9.]+)s',path.read_text())
    return dict(samples=len(rows),median_rtf=statistics.median(float(t)/float(n) for n,t in rows))


def report(root):
    results={}
    for lang,device in [('ar','npu-final-ar'),('en','npu-unprofiled')]:
        lines=(root/f'cpu-{lang}.txt').read_text().strip().splitlines()
        hypothesis=(root/f'{device}.txt').read_text().strip()
        results[lang]=dict(cpu_unique=len(set(lines)),cpu=timed(root/f'cpu-{lang}.log'),
                           npu=timed(root/f'{device}.log'),raw=rates(lines[0],hypothesis),
                           normalized=rates(normalize(lines[0]),normalize(hypothesis)))
    return results


if __name__=='__main__':
    assert distance('cat','cut')==1 and distance('abc','ac')==1 and distance('','abc')==3
    assert normalize('Test,  42!')=='test 42'
    print(json.dumps(report(Path('.runtime/article-audio')),indent=2))
