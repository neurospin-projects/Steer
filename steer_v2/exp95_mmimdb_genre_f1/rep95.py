"""Exp95 report: LaTeX text with the numbers of tables/*.json.   python3 rep95.py   -> report95.tex"""
import os

import numpy as np

import tab95 as T

A, M, O, R, NM, G = T.A, T.M, T.OUT, T.R, T.NM, T.G; ci = lambda c, k="f1", p="R0", h="genre", i=23: f"{T.gap(c, h, k, p)['mean'][i]:+.1f} [{T.gap(c, h, k, p)['ci'][i][0]:+.1f}, {T.gap(c, h, k, p)['ci'][i][1]:+.1f}]"; cn = O["counts"]; L = ", ".join; rp = O["reproducible"]; miss = [n for m, n in (("CrossSelf", "Cross+Self"), ("DeCUR", "DeCUR"), ("InfMasking", "InfMasking")) if T.n1.get(m, 0) < 3]; g3 = lambda k: f"{O['gain'][k]['mean']:+.2f} [{O['gain'][k]['ci'][0]:+.2f}, {O['gain'][k]['ci'][1]:+.2f}]"; mo = lambda k: f"{O['modality'][k][0]:+.2f} ($p={O['modality'][k][1]:.2f}$)"; ab = lambda c, k, p, r=None: M(A(R["base"][f"{c}|{p}|{k}"]["seeds"])[:, 23]) if r is None else R["base"][f"{c}|{p}|{k}"]["all"][r][23]; e = lambda s: s.replace("%", r"\%")      # noqa: E731
rows = "\n".join(f"{NM[c]} & {ci(c)} & {ci(c, 'f1c', 'R1')} & {ci(c, 'ap')} & {ci(c, 'f1', 'O')} & {ci(c, 'ap', 'O')} \\\\" for c in T.ALL); cnt = "\n".join(f"{NM[c]}{' (' + str(T.n1[c]) + ' seed)' if T.n1[c] == 1 else ''} & " + " & ".join(f"{cn[k][NM[c]][0]} / {cn[k][NM[c]][1]} / {cn[k][NM[c]][2]}" for k in ("R0|f1|genre", "R0|f1|globalmacro", "R0|ap|genre", "O|f1|genre", "O|ap|genre")) + r" \\" for c in T.ALL); both = [g for g in rp["54E|R0|f1"] if g in rp["54E|R0|ap"] and g in rp["54E|O|ap"]]; B = O["beats all"]
def agg(h, i, w):
    """the verdict of each method on an aggregate: interval of the films on one side of 0 and the same sign on every seed"""
    o = {"above": [], "level with": [], "below": []}
    for c in T.ALL: g = T.gap(c, h); a = np.array(g["seeds"]); a = a[:, i] if a.ndim == 2 and a.shape[1] > i else a[i]; o["above" if g["ci"][i][0] > 0 and a.min() > 0 else "below" if g["ci"][i][1] < 0 and a.max() < 0 else "level with"].append(NM[c])      # noqa: E701,E702
    return "on " + w + " F1 is " + "; ".join(f"{k} {L(v)}" for k, v in o.items() if v)


t = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=2.1cm]{geometry}\usepackage{booktabs,graphicx,amsmath,hyperref,caption,placeins,textcomp}\usepackage[utf8]{inputenc}\captionsetup{font=small}\setlength{\parskip}{3pt}\setlength{\parindent}{0pt}
\title{EXP95. MM-IMDb genre by genre: the F1 advantage of STEER depends on the released probe}\author{}\date{2 January 2027}
\begin{document}\maketitle
\textbf{Status.} Complementary analysis, motivated by a discrepancy already observed between F1 and AP. Protocol frozen before the new scores. No network was trained. """ + (f"Not complete yet: {L(miss)} (training still running); their columns are added by the same code." if miss else "All methods have three seeds.") + r"""

\section*{Answers}
\begin{enumerate}
\item \textbf{Why better on F1 and worse on AP?} The two tables used two different classifiers. The F1 table came from the released CoMM probe, the AP table from ours. """ + f"""Against CoMM the measure hardly matters: with the released probe STEER is ahead on F1 ({ci('comm')}) and on AP ({ci('comm', 'ap')}); with our probe the difference is {ci('comm', 'f1', 'O')} on F1 and {ci('comm', 'ap', 'O')} on AP. Against FactorCL the same released scores give {ci('factorcl')} on F1 at threshold 1/2 but {ci('factorcl', 'ap')} on AP: FactorCL orders the films better, its decisions are more cautious (recall {ab('factorcl', 'rec', 'R0'):.0f} against {M(T.land('rec', 'R0', 'test')[:, 15, 23]):.0f}), and its advantage returns when the threshold is chosen on validation films ({ci('factorcl', 'f1c', 'R1')}).""" + r"""
\item \textbf{Genres where STEER has the higher F1} (released probe, higher / supported / supported in the other direction, of 23): """ + L(f"{NM[c]} {cn['R0|f1|genre'][NM[c]][0]}/{cn['R0|f1|genre'][NM[c]][1]}/{cn['R0|f1|genre'][NM[c]][2]}" for c in T.ALL) + f". Above every external method of the main table: {len(B['numerically'])} genres numerically{' (' + L(B['numerically']) + ')' if B['numerically'] else ''}, {len(B['supported'])} supported." + r"""
\item \textbf{Does a preference per genre improve macro F1?} No. """ + f"Against one common preference {g3('genre-globalmacro')}, against the centroid {g3('genre-centroid')}. The common preference gains {g3('globalmacro-centroid')} over the centroid." + r"""
\item \textbf{More reproducible under F1?} No, less. """ + f"Genres with reproducible steering and preference: {len(rp['54E|R0|f1'])} of 23 with F1, {len(rp['54E|R0|ap'])} with AP of the same probe, {len(rp['54E|O|ap'])} with AP of our probe (the earlier result, found again). Mean rank correlation between seeds {O['seed_rho']['54E|R0|f1']:.2f}, {O['seed_rho']['54E|R0|ap']:.2f} and {O['seed_rho']['54E|O|ap']:.2f}." + r"""
\item \textbf{Genres with the strongest evidence for steering:} """ + L(both) + f". They pass with F1 and with AP of both probes. With F1 alone: {L(rp['54E|R0|f1'])}. In none of them does STEER have the highest F1." * 1 + r"""
\item \textbf{Does the preference follow the useful modality?} Not shown. """ + f"Chosen preference against the advantage of the plot over the poster: {mo('network inputs | V1, F1')}. The slope of the landscape gives {mo('network inputs | slope, F1')} with F1 and {mo('network inputs | slope, AP')} with AP, but {mo('network inputs | slope, AP our probe')} with AP of our probe. These secondary tests are not corrected for their number." + r"""
\item \textbf{What can be claimed.} With CoMM's released protocol and one common preference, STEER """ + agg("globalweighted", 24, "weighted") + r""", and """ + agg("globalmacro", 23, "macro") + r""". The condition must be written with the claim: with our probe STEER is level with or below every method on F1, and above GMC only on AP. MM-IMDb supports ``the preference changes what the representation contains, reproducibly for many genres under AP''. It does not support better representations than the competitors, a gain from choosing a preference per genre, or a semantic reading of the preference.
\item \textbf{Main paper:} aggregate table with both probes side by side (Table~\ref{tab:T5_aggregate}), Figure~6, and the number of genres with reproducible steering for both measures. \textbf{Appendix:} Tables~\ref{tab:T1_genre_f1}--\ref{tab:T4_metric_sensitivity}, \ref{tab:T6_decomposition} and the remaining figures.
\end{enumerate}

\section*{What differs between the two evaluations}
\begin{center}\small\begin{tabular}{lll}\toprule & Released CoMM probe & Our probe\\\midrule
Inputs & unit norm blocks & the same, then standardised\\ Class weights & equal & balanced\\ C & one for all genres, best validation macro F1 & one per genre, best validation AP\\ Final fit & training and validation films & training films\\ Decision & probability 1/2 & none for AP\\ Preference & one for all genres & one per genre\\\bottomrule\end{tabular}\end{center}
Neither uses test films for C, threshold, preference or epoch. The released CoMM script keeps the training epoch with the best \emph{test} F1; our runs use the last epoch. Every stored genre F1 and AP came out again with difference 0.0000. Macro F1 is the mean of the 23 genre F1 (largest error """ + f"{O['macro_identity']:.0e}" + r""") and weighted F1 their mean weighted by test films; both equal the values of Exp78.

\section*{Where the difference arises}
\begin{center}\small\resizebox{\linewidth}{!}{\begin{tabular}{lccccc}\toprule STEER minus & Released, F1 & Released without final fit, F1, validation threshold & Released, AP & Our probe, F1 & Our probe, AP\\\midrule
""" + rows + r"""
\bottomrule\end{tabular}}\end{center}
Mean of 23 genres, one preference per genre, 95~\% interval over films. At the centroid, without any selection, the pattern is the same (Table~\ref{tab:T6_decomposition}), so the choice of the preference is not the cause.

\textbf{The step that matters is C.} Macro F1 at threshold 1/2 rewards weak regularisation, because rare genres are then predicted more often. The released rule picks C between 100 and 1,000,000 for the methods with unit-norm inputs (CoMM and FactorCL, read without normalisation as released: 0.01 to 1). """ + f"AP then falls: CLIP-style {ab('shared', 'ap', 'R1'):.1f} against {ab('shared', 'ap', 'R2'):.1f} with C per genre, FOCAL-noTemp {ab('FOCALnoTemp', 'ap', 'R1'):.1f} against {ab('FOCALnoTemp', 'ap', 'R2'):.1f}, STEER at the centroid {M(T.land('ap', 'R1', 'test')[:, 15, 23]):.1f} against {M(T.land('ap', 'R2', 'test')[:, 15, 23]):.1f}." + r"""

\textbf{Observation made afterwards, not in the protocol.} The loss is larger for wide inputs (encoders, 1,536 columns) than for narrow ones (our four heads, 512). One network shows it alone: for P, """ + f"the heads have the higher AP with the released probe ({ab('P', 'ap', 'R0', 'heads'):.1f} against {ab('P', 'ap', 'R0', 'enc'):.1f} for its encoders) and the lower one with C per genre ({ab('P', 'ap', 'R2', 'heads'):.1f} against {ab('P', 'ap', 'R2', 'enc'):.1f})." + r""" Part of STEER's advantage with the released probe is thus the smaller width of its heads.

\section*{Numbers of genres}
\begin{center}\small\begin{tabular}{lccccc}\toprule STEER against & Released F1, per genre & Released F1, common & Released AP & Our probe F1 & Our probe AP\\\midrule
""" + cnt + r"""
\bottomrule\end{tabular}\end{center}
Higher mean / supported for STEER / supported for the other method (Holm over 23 genres, $p<0.05$, same sign for all seeds; a method with one seed is compared with its single value). Genres with reproducible steering, reproducible preference and an F1 above every external method: """ + (L(B["steering_and_numerical"]) or "none") + r""".

\section*{Agreement between measures}
V1 consensus with F1 and AP of the same probe: """ + f"identical in {O['measures']['f1 / ap']['exact']} genres of 23 and within one grid step in {O['measures']['f1 / ap']['regional']} (expected by chance {O['chance']['exact']:.1f} and {O['chance']['regional']:.1f}); mean rank correlation of the 16 preferences {O['measures']['f1 / ap']['rho_mean']:.2f}. F1 and AUROC: {O['measures']['f1 / auc']['exact']}, {O['measures']['f1 / auc']['regional']}, {O['measures']['f1 / auc']['rho_mean']:.2f}. The measures agree on the shape of the landscape more than on its highest point. The two consensus rules lie within one step in {O['v1_regional']['54E|R0|f1']['same']} of the {O['v1_regional']['54E|R0|f1']['declared']} genres where the regional rule declares a consensus." + r"""

\section*{Limits}
Intervals resample films, not training seeds; three seeds. Genres with few films have noisy validation F1, which lowers reproducibility. The best baseline of Table~\ref{tab:T3_selection_effect} is chosen on test scores, against STEER. A probe was not chosen here as the right one: both are reported.
\FloatBarrier\clearpage
""" + "\n".join(r"\input{tables/%s}" % n for n in ("T1_genre_f1", "T2_preferences", "T3_selection_effect", "T4_metric_sensitivity", "T5_aggregate", "T6_decomposition")) + r"\clearpage" + "\n".join(r"\begin{figure}[p]\centering\includegraphics[width=%s\linewidth]{figures/%s.pdf}\caption{%s}\end{figure}" % q for q in ((1, "fig1_genre_differences", "STEER minus each method, F1 of each genre."), (.95, "fig2_simplex_f1", "Validation F1 over the simplex for the 23 genres, choice of each seed and V1 consensus."), (.9, "fig3_f1_against_ap", "Agreement of the landscapes of F1 and AP."), (.9, "fig4_modality_strength", "Strength of each modality alone and selected preference."), (.65, "fig5_performance_reproducibility", "Performance and reproducibility of the preference."), (1, "fig6_probe_steps", "Mean difference along the steps from the released probe to ours."))) + r"""
\clearpage\input{tables/S1_genre_f1_all_methods}\input{tables/S4_absolute_by_probe}
\end{document}
"""
open(os.path.join(T.H, "report95.tex"), "w").write(t.replace("±", r"$\pm$")); [open(os.path.join(T.T, f), "w").write(s) for f, s in [(f, open(os.path.join(T.T, f)).read().replace("±", r"$\pm$")) for f in os.listdir(T.T) if f.endswith(".tex")]]
