"use client";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { CITIES, INR_PER_AED, inr, neighbours, predict, trainModel, type FlatInput } from "../lib/ml";
import { addSaved, loadSaved } from "../lib/store";
type NumKey="areaSqft"|"bhk"|"bathrooms"|"floor"|"ageYears"|"metroKm"|"locality";
const SLIDERS:{key:NumKey;label:string;min:number;max:number;step:number;unit:string}[]=[{key:"areaSqft",label:"Area",min:300,max:3000,step:50,unit:" sq ft"},{key:"bhk",label:"BHK",min:1,max:5,step:1,unit:""},{key:"bathrooms",label:"Bathrooms",min:1,max:4,step:1,unit:""},{key:"floor",label:"Floor",min:0,max:30,step:1,unit:""},{key:"ageYears",label:"Building age",min:0,max:40,step:1,unit:" yrs"},{key:"metroKm",label:"Metro distance",min:0,max:10,step:0.1,unit:" km"},{key:"locality",label:"Locality score",min:1,max:10,step:0.5,unit:"/10"}];
const FURN=["Unfurnished","Semi-furnished","Furnished"];
export default function Predictor(){
const m=useMemo(trainModel,[]);
const [input,setInput]=useState<FlatInput>({city:"Indore",areaSqft:900,bhk:2,bathrooms:2,floor:3,parking:1,ageYears:5,furnishing:1,metroKm:1.5,locality:7});
const [note,setNote]=useState("");const [savedMsg,setSavedMsg]=useState("");const [history,setHistory]=useState<ReturnType<typeof loadSaved>>([]);const [cityQuery,setCityQuery]=useState("");
useEffect(()=>{setHistory(loadSaved())},[]);
const p=predict(m,input);const comps=neighbours(m,input,5);
const isDubai=(input.city as string)==="Dubai";
const money=(v:number,city:string=input.city)=>city==="Dubai"?"AED "+Math.round(v/INR_PER_AED).toLocaleString("en-IN"):inr(v);
const shownCities=CITIES.filter(c=>c.toLowerCase().includes(cityQuery.trim().toLowerCase()));
const whatIf=[{label:"+1 BHK",delta:predict(m,{...input,bhk:Math.min(5,input.bhk+1)}).value-p.value},{label:"Fully furnished",delta:predict(m,{...input,furnishing:2}).value-p.value},{label:"1 km closer to metro",delta:predict(m,{...input,metroKm:Math.max(0,input.metroKm-1)}).value-p.value}];
const set=(patch:Partial<FlatInput>)=>{setInput({...input,...patch});setSavedMsg("")};
const save=()=>{addSaved({input,value:p.value,low:p.low,high:p.high,note});setHistory(loadSaved());setSavedMsg("Saved. Find it under Saved, and in your history below.")};
return(<main className="overflow-hidden">
<section className="relative mx-auto grid max-w-7xl gap-8 px-4 pb-14 pt-8 sm:px-6 lg:grid-cols-2 lg:gap-12 lg:pt-14">
<div className="flex flex-col justify-center py-4 lg:py-16">
<p className="rise text-xs font-bold uppercase tracking-[0.22em] text-black/50">Rent estimates · synthetic dataset, labelled as such</p>
<h1 className="rise rise-1 mt-5 text-5xl font-black leading-[0.95] tracking-tight sm:text-7xl">What should<br/>this flat<br/>rent for<span className="text-[#f2620f]">?</span></h1>
<p className="rise rise-2 mt-6 max-w-md text-lg leading-relaxed text-black/60">Pick a city anywhere in India — or Dubai — describe the flat, and get an itemised estimate, printed like a receipt.</p>
<div className="rise rise-3 mt-8 flex flex-wrap gap-x-8 gap-y-3 text-sm"><span><b className="block text-2xl">{CITIES.length}</b>cities, incl. Dubai</span><span><b className="block text-2xl">Ridge</b>regression, from scratch</span><span><b className="block text-2xl">Synthetic</b>training data — never real listings</span></div>
<div className="rise rise-3 mt-10 flex max-w-lg items-center justify-between gap-3 rounded-full bg-white/70 p-2 pl-5 shadow-lg shadow-black/5 ring-1 ring-black/5 backdrop-blur"><span className="truncate text-sm text-black/60">{input.city} · {input.bhk} BHK · {input.areaSqft} sq ft</span><a href="#predict" className="shrink-0 rounded-full bg-[#f2620f] px-5 py-2.5 text-sm font-bold text-white transition hover:-translate-y-0.5">Estimate</a></div>
</div>
<div id="predict" className="dusk relative overflow-hidden rounded-[2rem] px-4 py-10 sm:px-8">
<div aria-hidden className="wordmark pointer-events-none absolute left-0 top-6 flex whitespace-nowrap text-[7rem] font-black lowercase leading-none text-white/35 sm:text-[9rem]"><span>price prophet&nbsp;</span><span>price prophet&nbsp;</span></div>
<div className="receipt print relative mx-auto mt-24 max-w-md px-6 py-7 font-mono text-sm sm:mt-28">
<p className="text-center text-2xl font-black lowercase tracking-tight">price prophet</p>
<p className="mt-1 text-center text-xs uppercase tracking-widest text-black/50">rent estimate · synthetic data</p>
<div className="my-5 border-t border-dashed border-black/40"/>
<input value={cityQuery} onChange={e=>setCityQuery(e.target.value)} placeholder="Search city — try Jaipur or Dubai" aria-label="Search city" className="mb-2 w-full rounded-full bg-black/5 px-4 py-2 font-sans text-sm outline-none placeholder:text-black/35 focus:ring-2 focus:ring-[#f2620f]"/>
<div className="flex max-h-28 flex-wrap gap-1.5 overflow-y-auto pr-1 font-sans">{shownCities.map(c=>(<button key={c} onClick={()=>set({city:c as FlatInput["city"]})} className={input.city===c?"rounded-full bg-[#161513] px-3 py-1 text-xs font-bold text-white":"rounded-full bg-black/5 px-3 py-1 text-xs font-semibold text-black/60 hover:bg-black/10"}>{c}</button>))}{shownCities.length===0&&<span className="text-xs text-black/50">No city matches that search.</span>}</div>
<div className="mt-5 space-y-3.5 font-sans">{SLIDERS.map(s=>(<label key={s.key} className="block"><span className="flex justify-between text-xs font-semibold"><span className="text-black/60">{s.label}</span><span>{input[s.key]}{s.unit}</span></span><input aria-label={s.label} type="range" min={s.min} max={s.max} step={s.step} value={input[s.key]} onChange={e=>set({[s.key]:Number(e.target.value)} as Partial<FlatInput>)} className="w-full"/></label>))}</div>
<div className="mt-5 grid grid-cols-3 gap-1.5 font-sans">{FURN.map((f,i)=>(<button key={f} onClick={()=>set({furnishing:i})} className={input.furnishing===i?"rounded-full bg-[#161513] px-2 py-1.5 text-[11px] font-bold text-white":"rounded-full bg-black/5 px-2 py-1.5 text-[11px] font-semibold text-black/60"}>{f}</button>))}</div>
<button onClick={()=>set({parking:input.parking?0:1})} className="mt-3 w-full rounded-full bg-black/5 py-1.5 font-sans text-xs font-semibold text-black/70">Parking: {input.parking?"yes":"no"} — tap to change</button>
<div className="my-5 border-t border-dashed border-black/40"/>
<p className="flex items-baseline justify-between"><span className="uppercase tracking-widest text-black/50">Total / month</span><span className="text-3xl font-black tracking-tight">{money(p.value)}</span></p>
<p className="mt-1 flex justify-between text-xs text-black/50"><span>likely range</span><span>{money(p.low)} – {money(p.high)}</span></p>
{isDubai&&<p className="mt-2 text-xs leading-relaxed text-black/50">Dubai shown in AED at an assumed ₹{INR_PER_AED} = AED 1 (INR equivalent {inr(p.value)}). Synthetic estimate — not a live exchange rate or real Dubai listings.</p>}
<div className="barcode mt-6" aria-hidden/>
<p className="mt-2 text-center text-[10px] uppercase tracking-[0.3em] text-black/40">retain for your records</p>
<input value={note} onChange={e=>setNote(e.target.value)} placeholder="Note (optional) — e.g. near office" className="mt-5 w-full rounded-full bg-black/5 px-4 py-2.5 font-sans text-sm outline-none placeholder:text-black/35 focus:ring-2 focus:ring-[#f2620f]"/>
<button onClick={save} className="mt-3 w-full rounded-full bg-[#f2620f] py-3 font-sans text-sm font-bold text-white transition hover:-translate-y-0.5">Save this estimate</button>
{savedMsg&&<p className="mt-3 text-center font-sans text-xs font-semibold text-black/60">{savedMsg}</p>}
</div></div></section>
<section className="mx-auto grid max-w-7xl gap-5 px-4 pb-14 sm:px-6 lg:grid-cols-3">
<div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-black/5"><h2 className="text-lg font-black">How the total is built</h2><div className="mt-4 space-y-2 font-mono text-sm">{p.contributions.map((part,i)=>(<p key={i} className="flex justify-between gap-3 border-b border-dashed border-black/15 pb-2"><span className="text-black/60">{part.label}</span><span className="font-bold">{part.amount<0?"−":"+"}{money(Math.abs(part.amount))}</span></p>))}</div></div>
<div className="rounded-3xl bg-[#17344d] p-6 text-white shadow-sm"><h2 className="text-lg font-black">What would change it?</h2><div className="mt-4 space-y-2 font-mono text-sm">{whatIf.map(w=>(<p key={w.label} className="flex justify-between gap-3 border-b border-dashed border-white/25 pb-2"><span className="text-white/70">{w.label}</span><span className="font-bold text-[#ffb27a]">{w.delta<0?"−":"+"}{money(Math.abs(w.delta))}</span></p>))}</div><p className="mt-4 text-sm text-white/60">Same model, one detail changed at a time.</p></div>
<div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-black/5"><h2 className="text-lg font-black">Closest synthetic flats</h2><div className="mt-4 space-y-2 font-mono text-sm">{comps.map((c,i)=>(<p key={i} className="flex justify-between gap-3 border-b border-dashed border-black/15 pb-2"><span className="text-black/60">{c.flat.city} · {c.flat.bhk} BHK · {c.flat.areaSqft} sq ft</span><span className="font-bold">{money(c.flat.rent,c.flat.city)}</span></p>))}</div><p className="mt-4 text-sm text-black/50">From the synthetic training set — not real listings.</p></div>
</section>
<section className="mx-auto max-w-7xl px-4 pb-20 sm:px-6"><div className="flex items-end justify-between gap-4"><h2 className="text-3xl font-black tracking-tight">Saved history</h2><Link href="/saved" className="shrink-0 rounded-full bg-[#161513] px-4 py-2 text-sm font-bold text-white">Open Saved</Link></div>{history.length===0?<p className="mt-5 rounded-3xl bg-white p-6 text-black/55 ring-1 ring-black/5">Nothing saved yet. Save an estimate above and it will stay here, on this device.</p>:<div className="mt-5 overflow-hidden rounded-3xl bg-white font-mono text-sm ring-1 ring-black/5">{history.slice(0,6).map(s=>(<p key={s.id} className="flex flex-wrap justify-between gap-2 border-b border-dashed border-black/15 px-6 py-4 last:border-0"><span>{s.input.city} · {s.input.bhk} BHK · {s.input.areaSqft} sq ft{s.note?` · ${s.note}`:""}</span><span className="font-bold">{money(s.value,s.input.city)}/mo</span></p>))}</div>}</section>
<footer className="border-t border-black/10 py-8 text-center text-sm text-black/45">Price Prophet — ridge regression trained on a synthetic, clearly labelled dataset covering Indian cities and Dubai. Estimates only; not real market data.</footer>
</main>)}
