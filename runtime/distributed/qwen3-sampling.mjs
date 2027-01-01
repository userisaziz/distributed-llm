export function sampleLogits(logits,{temperature=0,topK=0,topP=1,random=Math.random}={}){
  if(!(logits instanceof Float32Array)&&!Array.isArray(logits))throw new TypeError("logits must be an array");
  if(!logits.length||!logits.every(Number.isFinite))throw new RangeError("logits must be non-empty and finite");
  if(!Number.isFinite(temperature)||temperature<0)throw new RangeError("temperature must be >= 0");
  if(!Number.isSafeInteger(topK)||topK<0)throw new RangeError("topK must be a non-negative integer");
  if(!Number.isFinite(topP)||topP<=0||topP>1)throw new RangeError("topP must be in (0, 1]");
  let best=0;for(let i=1;i<logits.length;i++)if(logits[i]>logits[best])best=i;
  if(temperature===0)return best;
  const candidates=Array.from({length:logits.length},(_,id)=>({id,score:logits[id]/temperature})).sort((a,b)=>b.score-a.score);
  const selected=topK?candidates.slice(0,topK):candidates;
  const max=selected[0].score;let total=0;
  for(const c of selected){c.weight=Math.exp(c.score-max);total+=c.weight;}
  let cutoff=selected.length;
  if(topP<1){let cumulative=0;cutoff=0;for(;cutoff<selected.length;cutoff++){cumulative+=selected[cutoff].weight/total;if(cumulative>=topP){cutoff++;break;}}}
  const kept=selected.slice(0,Math.max(1,cutoff));total=kept.reduce((s,c)=>s+c.weight,0);
  let target=random()*total;
  for(const c of kept){target-=c.weight;if(target<=0)return c.id;}
  return kept[kept.length-1].id;
}
