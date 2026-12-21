from drawing import save

body = r"""\draw[thick] (0,0) ellipse (4 and 2);
\node at (2.9,.8) {$M$};
\draw[dashed,thick,fill=black!8] (-1,0) ellipse (2.4 and 1.4);
\draw[very thick,black!70!black,fill=black!25] (-1,0) ellipse (1.3 and .65) node[black] {$NW$};
\node at (-1,1) {$U_\varepsilon(NW)$};
\draw[->,thick,black] (3,-.4) node[above] {$p$} .. controls (2,-1.7) and (1,-.4) .. (.1,-.81);
\fill (3,-.4) circle(2pt);"""
save(14, body)
