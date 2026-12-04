"""User-paced reading on the local conversation ledger. Each request can advance at most one section."""
import json
import re
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def poem_book():
    volume=json.loads((Path(__file__).parent/"data/tang_300.json").read_text(encoding="utf-8"))
    return tuple(f"{p['author']}《{p['title']}》\n{p['text']}" for p in volume["poems"])


SOURCE = re.compile(r"(?:原文|正文)(?:如下|是|为)?[：:]\s*",re.I)
SPEAK = re.compile(r"(?:^|[，,。！!：:\s])(?:小寻[，, ]*)?(?:现在|今天|今晚)?(?:"
                   r"我(?:今晚|今天|现在|这次|这一回)?(?:很)?(?:想听|想请你|想让(?:你|小寻)|希望你|要听)|"
                   r"(?:(?:能不能|可不可以|可以|请你|请|帮我|给我|为我|你|先|从头(?:到尾)?|完整|逐字|把|来|想听)\s*)*"
                   r"(?:背诵|背出|朗读|读给|读|念|讲|说书|听|背))")
HUGE = re.compile(r"整(?:部|本|套|篇|夜|晚)|全(?:集|本|部|篇|文|书)|从头到尾|一口气|不停(?:地|歇)?|一直讲|三百首|(?:半|[一二两三四五六七八九十\d]+)(?:个)?(?:小时|钟头)|通宵")
COUNT = re.compile(r"([一二两三四五六七八九十\d]+)\s*(?:小?节|段|回|首|篇|章)")
CONTINUE = re.compile(r"^(?:(?:那就|那么|那|小寻|好(?:的|啊|呀)?|嗯|可以|好吧)[，,。!！\s]*)*(?:我(?:还)?在听(?=$|[，,。！!\s]|你[读讲说])|继续|接着|下一(?:节|段|首|章|回)|往下|开始|先(?:来|听|读|念|讲|背)|就(?:听|读|念)|只(?:听|读)|还是(?:听|要)|我(?:想|要)听|我(?:确认|坚持)|就按|坚持|全篇|都要|整部|读完|来一|听一|没问题|确认|只要)")
STOP = re.compile(r"^(?:小寻[，, ]*)?(?:先)?(?:停(?:一下|一停|止|吧|了)?|暂停|取消|不读了|别读了|先别读|不用读了|不听了|别念了|换(?:个)?话题)(?=$|[。！!，,\s])")
NUMBERS = {"一":1,"二":2,"两":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9,"十":10}


def sections(source):
    result=[]
    for line in re.split(r"\n+",source):
        line=line.strip()
        if not line:
            continue
        while len(line)>360:
            cut=max(line.rfind(mark,100,360) for mark in "。！？；，")
            cut=cut+1 if cut>=0 else 360
            result.append(line[:cut])
            line=line[cut:]
        if line:
            result.append(line)
    return result


class Reading:
    def __init__(self,ledger):
        self.ledger=ledger
        self.creative_seeds={}
        with ledger.tx() as db:
            db.execute("CREATE TABLE IF NOT EXISTS local_readings(thread TEXT PRIMARY KEY, body TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS local_reading_receipts(thread TEXT,id TEXT,turn TEXT,PRIMARY KEY(thread,id))")

    def replay(self,thread,ident):
        with self.ledger.tx() as db:
            row=db.execute("SELECT turn FROM local_reading_receipts WHERE thread=? AND id=?",(thread,ident)).fetchone()
            if not row:
                return None
            row_state=db.execute("SELECT body FROM local_readings WHERE thread=?",(thread,)).fetchone()
            state=json.loads(row_state[0]) if row_state else {}
            return row[0], (state.get("last_text") if state.get("last_id")==ident else None)

    @staticmethod
    def _save(db,thread,state):
        db.execute("INSERT OR REPLACE INTO local_readings VALUES (?,?)",(thread,json.dumps(state,ensure_ascii=False)))

    def handle(self,thread,ident,turn,text,outer):
        match=SOURCE.search(text)
        source=sections(text[match.end():]) if match else []
        count=COUNT.search(re.sub(r"唐[诗詩]三百首", "", outer))
        count=(int(count[1]) if count[1].isdigit() else NUMBERS.get(count[1])) if count else None
        requested = bool(SPEAK.search(outer) or re.search(r"^(?:请你?|麻烦你)?把[^。！？]{1,70}(?:背|念|朗读|读给我)", outer))
        asking=bool(requested and HUGE.search(outer))
        named=re.search(r"《([^《》]+)》",outer) if requested else None
        known=None
        if named and not re.search(r"唐[詩诗]三百首",named[1]):
            aliases={"春晓":"春曉","登鹳雀楼":"登鸛雀樓","静夜思":"靜夜思"}
            title=aliases.get(named[1],named[1])
            known=next((piece for piece in poem_book() if f"《{title}》" in piece),None)
        short_source=bool(source and requested and len("".join(source))<=360 and re.search(r"这首|短诗|小诗",outer))
        direct_short=known if known and len(known)<=360 else "\n".join(source) if short_source else None
        poems="唐诗" in outer or "唐詩" in outer
        selected=poems and count and SPEAK.search(outer) and not HUGE.search(outer)
        with self.ledger.tx() as db:
            row=db.execute("SELECT body FROM local_readings WHERE thread=?",(thread,)).fetchone()
            state=json.loads(row[0]) if row else None
            if not (asking or selected or state or direct_short):
                return None
            if direct_short:
                state={"kind":"source","sections":[],"pos":1,"phase":"done","remaining":0}
                response=direct_short
            elif asking or (selected and (not state or state["phase"]=="done" or state["kind"]!="poems")):
                kind="source" if source else "poems" if poems else "story" if "故事" in outer and not re.search(r"原文|背诵|朗读",outer) else "source"
                state={"kind":kind,"sections":source,
                       "pos":0,"phase":"confirm","remaining":None}
                if kind=="story":
                    self.creative_seeds[thread]=outer
                if not selected:
                    caveat=f"我手边这版《唐诗三百首》有{len(poem_book())}个编号篇目。" if kind=="poems" else ""
                    question="你想先听几首，还是从头分节听全书？" if kind=="poems" else "你想先听一小节，还是分几节慢慢来？"
                    response=caveat+question
                else:
                    response=None
            elif re.match(r"^(?:先)?换(?:个)?话题[，,。].+",outer):
                state["phase"]="away"
                state.pop("last_text",None)
                self._save(db,thread,state)
                return None
            elif any(STOP.match(clause.strip()) for clause in re.split(r"[，,。！!]",outer)):
                state["phase"]="paused"
                response="好，先停在这里。"
            elif state["phase"]=="done" and not source:
                return None
            elif source:
                state.update(kind="source",sections=source,pos=0,phase="confirm")
                response="原文收到了。先读一小节，还是想听几节？"
            elif not (CONTINUE.search(outer.strip()) or (count and re.fullmatch(r"[一二两三四五六七八九十\d]+(?:首|小?节|段|章|回)[。！! ]*",outer))):
                if state["phase"] not in {"done","away"}:
                    state["phase"]="away"
                    state.pop("last_text",None)
                    self._save(db,thread,state)
                return None
            elif state["phase"]=="away" and not re.search(r"读|念|朗读|诗|刚才的故事|刚才的原文",outer):
                return None
            elif state["phase"]=="confirm" and not count and not re.search(r"全部|全篇|全书|全程|坚持|整部|按你说的",outer):
                response="想先听一小节，还是几节？"
            else:
                response=None
            prompt=None
            if response is None:
                if count:
                    state["remaining"]=count
                elif state["remaining"]==0:
                    state["remaining"]=1
                kind=state["kind"]
                available = poem_book() if kind=="poems" else state["sections"]
                if kind=="story":
                    seed=self.creative_seeds.get(thread)
                    if not seed:
                        response="请把要继续讲的故事主题或上一节结尾再告诉我。"
                    else:
                        prompt=f"对方已经确认分节听这段创作：{seed}。承接之前的故事，写第{state['pos']+1}节，到自然停顿就收住。"
                        state["phase"]="generating"
                elif not available:
                    response="我还没有这部作品可核对的原文。请把要读的正文贴来，我会按原文分节读。"
                elif state["pos"]>=len(available):
                    response="已读完手边的原文。"
                    state["phase"]="done"
                else:
                    response=available[state["pos"]]
                    state["pos"]+=1
                    if state["remaining"] is not None:
                        state["remaining"]-=1
                    if state["pos"]==len(available):
                        state["phase"]="done"
                        response+="\n这版诗集读完了。" if kind=="poems" else "\n你给的原文读完了。"
                    else:
                        state["phase"]="paused" if state["remaining"]==0 else "ready"
                        response+="\n先停在这里。想听下一节时告诉我。"
            state.update(last_id=ident,last_text=response)
            self._save(db,thread,state)
            db.execute("INSERT INTO local_reading_receipts VALUES (?,?,?)",(thread,ident,turn))
            return response,prompt

    def finish_story(self,thread,ident,response,generated):
        with self.ledger.tx() as db:
            row=db.execute("SELECT body FROM local_readings WHERE thread=?",(thread,)).fetchone()
            if not row:
                return response
            state=json.loads(row[0])
            if state.get("last_id")!=ident or state["phase"]!="generating":
                return response
            if generated:
                state["pos"]+=1
                if state["remaining"] is not None:
                    state["remaining"]=max(0,state["remaining"]-1)
                response+="\n这节先到这里。想继续时告诉我。"
            state.update(phase="paused",last_text=response)
            self._save(db,thread,state)
            return response
