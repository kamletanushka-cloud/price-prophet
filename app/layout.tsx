import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import Nav from "../components/Nav";
import "./globals.css";
const sans=Inter({subsets:["latin"],variable:"--font-sans"});
const mono=JetBrains_Mono({subsets:["latin"],variable:"--font-mono"});
export const metadata:Metadata={title:"Price Prophet — what should this flat rent for?",description:"Itemised rent estimates from ridge regression trained on a synthetic, clearly labelled dataset. Not real market data."};
export default function RootLayout({children}:{children:React.ReactNode}){return(<html lang="en"><body className={`${sans.variable} ${mono.variable} bg-[#f6f2e9] text-[#161513] antialiased`}><Nav/>{children}</body></html>)}
