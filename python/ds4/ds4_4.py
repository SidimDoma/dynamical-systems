from drawing import axes, save

body = axes() + r"""\foreach \x/\lab in {-2/{U(p)},2/{\varphi^t(U(p))}}{
\draw[thick,fill=black!8] (\x,1.2) circle (.78) node[above=8mm] {$\lab$};
\fill (\x,1.2) circle (2pt);}
\draw[very thick,->] (-2,1.2) node[below] {$p$}--(2,1.2);
\foreach \y in {-1,-2}\draw[black,thick,->] (-3,\y)--(3,\y);"""
save(4, body)
