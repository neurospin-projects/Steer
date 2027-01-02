"""Exp95, report of the detailed analysis of each genre.   python3 grep95.py -> genre_report.tex"""
import json, os      # noqa: E401

import genre95 as Q

D = json.load(open(os.path.join(Q.H, "tables", "genre95.json"))); N, S, X, W = Q.NM, D["study"], D["sets"], D["wins"]; L = lambda l: ", ".join(l) or "none"; F, FA, O1, O2, T = list(S); g3 = lambda k: (lambda v: f"{v['mean'][Q.G]:+.2f} [{v['ci'][Q.G][0]:+.2f}, {v['ci'][Q.G][1]:+.2f}]")(Q.R["steer"]["54E|" + k]["gain"]["genre-globalmacro"]); mac = lambda m, k: (lambda g: f"{g['mean'][Q.G]:+.1f} [{g['ci'][Q.G][0]:+.1f}, {g['ci'][Q.G][1]:+.1f}]")(Q.R["gap"][f"{k}|genre|{m}"]); C = Q.COMP + ["SimCLR"]; df = D["differ"]; nA = lambda p, q: sum(v[q] for v in S[p]); by = {v["genre"]: v for v in S[F]}; f = lambda p: f"{df[p]['all']['within']:.2f} & {df[p]['all']['between']:.2f} & {df[p]['all']['p']:.4f}"      # noqa: E731
pend = L([N[m] for m in D["pending"]]); k5 = dict(zip(S, ("R0|f1", "R0|ap", "O|f1", "O|ap", "O|f1c"))); hw = df[F].get("highest mean")
t = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=1.8cm]{geometry}\usepackage{booktabs,graphicx,amsmath,hyperref,caption,placeins,pdflscape}\usepackage[utf8]{inputenc}\captionsetup{font=small}\setlength{\parskip}{3pt}\setlength{\parindent}{0pt}
\title{EXP95. MM-IMDb genre by genre: no supported win over every competitor}\author{}\date{\today}
\begin{document}\maketitle
\textbf{Status.} Analysis of stored scores; no network was trained. It follows results already seen, so it is descriptive. Selection rules, criteria and statistics are those frozen in Exp69 and Exp95. """ + (f"Pending: {pend} (training); their columns fill by the same code." if D["pending"] else "Every method is complete.") + r"""

\section*{Answers}
\begin{enumerate}
\item \textbf{Which genres does STEER win against every competitor?} With statistical support: """ + L(X[F]["highest mean, supported"]) + r""". By mean F1 only: """ + L(X[F]["highest mean without statistical support"]) + r""" (external methods); with SimCLR included: """ + L(X[F]["highest mean with SimCLR included"]) + r""". """ + f"With {len(Q.COMP) + 1} methods of equal quality, each would be first on about {Q.G / (len(Q.COMP) + 1):.1f} of {Q.G} genres by chance." + r"""
\item \textbf{Which genres meet the three objectives?} F1, released probe: """ + L(X[F]["A, B, above every external method"]) + r""". AP, released probe: """ + L(X[FA]["A, B, above every external method"]) + r""" (the margin is not supported). Our probe: """ + L(X[O1]["A, B, above every external method"] + X[O2]["A, B, above every external method"]) + r""".
\item \textbf{Do genres choose different regions?} With F1 and the released probe this is not shown: choices of two seeds for one genre are """ + f"{df[F]['all']['within']:.2f} apart, choices for two different genres {df[F]['all']['between']:.2f} ($p={df[F]['all']['p']:.2f}$)" + (f"; among the genres with the highest mean {hw['within']:.2f} against {hw['between']:.2f} ($p={hw['p']:.2f}$)" if hw else "") + r""". With AP and our probe it is: """ + f"{df[O2]['all']['within']:.2f} against {df[O2]['all']['between']:.2f} ($p={df[O2]['all']['p']:.4f}$)" + r""". Most reproducible choices lie between R and U2 (plot).
\item \textbf{Robust enough to highlight?} Steering and reproducible preference, yes, as properties of the representation: """ + L(D["AB_all_four"]) + r""" in the four protocols, """ + L(D["AB_three"]) + r""" in three. Superiority on single genres, no.
\item \textbf{What can be claimed?} One pretrained STEER model has usable preference effects on many genres. With the released probe its mean F1 is above FactorCL and CoMM. It is below InfMasking, DeCUR and SimCLR, and the advantage over FactorCL and CoMM disappears with our probe. A preference per genre does not improve on one global preference (macro F1 """ + g3("R0|f1") + r""").
\end{enumerate}

\section*{Counts of Exp95, by name (F1, released probe)}
\begin{center}\small\begin{tabular}{lp{7.6cm}p{3.6cm}p{3cm}}\toprule Against & STEER has the higher mean & supported & significantly below \\\midrule
""" + "\n".join(f"{N[m]} & {len(W[N[m]]['above'])}: {L(W[N[m]]['above'])} & {L(W[N[m]]['supported'])} & {L(W[N[m]]['below'])} \\\\" for m in C) + r"""
\bottomrule\end{tabular}\end{center}
First version of Exp95, highest mean on five genres: """ + L(D["old_first"]) + r""". Now: """ + L([v["genre"] for v in S[F] if v["ALL"]]) + r""". Adventure was lost with seeds 43 and 44 of Cross+Self, the other four when DeCUR and InfMasking were added. Scores: Table~\ref{tab:G3_highest_mean}.

\section*{Intersection of the objectives}
A: steering. B: reproducible preference. Supported: Holm over 23 genres and three seeds of three. No minimum gain over the centroid is required.
\begin{center}\small\begin{tabular}{p{3.9cm}p{3cm}p{3cm}p{3.3cm}p{3.3cm}}\toprule Set & F1, released & AP, released & F1, our probe & AP, our probe \\\midrule
""" + "\n".join(k.replace("significantly below a method", "significantly below a method (SimCLR included)") + " & " + " & ".join(L(X[p][k]) for p in (F, FA, O1, O2)) + r" \\[2pt]" for k in X[F]) + "\nA, B (number of genres) & " + " & ".join(f"{nA(p, 'A')}, {nA(p, 'B')}" for p in (F, FA, O1, O2)) + r""" \\
\bottomrule\end{tabular}\end{center}

\section*{Dependence on the evaluation}
Macro difference, STEER minus the method, 95 \% interval over films:
\begin{center}\small\begin{tabular}{lcccc}\toprule & F1, released & AP, released & F1, our probe & AP, our probe \\\midrule
""" + "\n".join(f"{N[m]} & " + " & ".join(mac(m, k5[p]) for p in (F, FA, O1, O2)) + r" \\" for m in C) + r"""
\bottomrule\end{tabular}\end{center}
\textbf{Stable across evaluations:} steering on many genres; no supported win over every method. \textbf{Dependent on the probe:} every statement of superiority, and the list of reproducible genres. Our probe uses balanced class weights, and F1 at threshold 1/2 penalises every method there; with a threshold chosen on validation films (Table~\ref{tab:G5_protocols}, column F1-T) the highest mean is on: """ + L(X[T]["highest mean without statistical support"]) + r""".

Distance between choices (0: same preference, 1: opposite vertices), with a permutation of genres inside each seed:
\begin{center}\small\begin{tabular}{lccc}\toprule Evaluation & same genre, two seeds & two genres & $p$ \\\midrule
""" + "\n".join(f"{p} & {f(p)} \\\\" for p in S) + r"""
\bottomrule\end{tabular}\end{center}

\section*{Limits}
\begin{itemize}
\item The strongest competitor of each genre is found on test films. This works against STEER.
\item Intervals resample films; they do not contain the variation between seeds (three seeds, printed in the tables).
\item Criteria A and B are applied to 23 genres without correction; some genres may pass by chance.
\item Starred genres have fewer than 250 test films.
\end{itemize}

\FloatBarrier\section*{Table for the main paper}
Illustrative genres, \textbf{chosen after the results} with three rules that also bring in the unfavourable ones.
\input{tables/G6_main_paper}
\FloatBarrier\section*{Figures}
\begin{figure}[h]\centering\includegraphics[width=.8\linewidth]{figures/fig7_difference_to_strongest_external}\caption{STEER minus the strongest external method for each genre. Filled: supported after Holm correction. Grey: the three seeds.}\end{figure}
\begin{figure}[h]\centering\includegraphics[width=.95\linewidth]{figures/fig8_simplex_selected_genres}\caption{Test F1 at the 16 preferences, mean of three seeds (range under each triangle; colours are scaled per triangle). Choices were made on validation films. Genres chosen after the results.}\end{figure}
\begin{figure}[p]\centering\includegraphics[height=.9\textheight]{figures/fig9_simplex_each_seed}\caption{Validation landscape of each seed, and test landscape.}\end{figure}
\clearpage\appendix\begin{landscape}\section*{Appendix: complete results}
""" + "\n".join(f"\\input{{tables/{n}}}\\clearpage" for n in ("G1_f1_released", "G2_preferences", "G3_highest_mean", "G4_classification", "G5_protocols", "G1b_ap_released", "G1c_f1_our_probe", "G1e_f1_our_probe_tuned_threshold", "G1d_ap_our_probe", "G2b_preferences_ap_released", "G2c_preferences_f1_our_probe", "G2d_preferences_ap_our_probe")) + r"""
\end{landscape}\end{document}
"""
open(os.path.join(Q.H, "genre_report.tex"), "w").write(t.replace("23 genres, p", "23 genres, $p$"))
