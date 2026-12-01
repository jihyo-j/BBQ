# equal_memory — BBQ vs DiskANN, SPANN and RaBitQ-SSD under 25 % / 50 % of BBQ's index memory (MS MARCO Qwen-1024, T=1)
# data: equal_memory.dat (make_equal_memory_dat.py)
load "../../common/plot/common.gp"
FONT = "Carlito"; FT = 6.5; FL = 7.0
LM = 22.0; GM = 16.0; RM = 6.0
PW = (COLW - LM - GM - RM) / 2.0
PHX = 62.0
PBOT = 17.5
W = COLW; H = PBOT + PHX + TTL + 1.0; OUT = "equal_memory"
eval SETTERM
set tics in nomirror scale TICMAJ,0 font ",".sprintf("%g",FT)

set style line 1 lc rgb C_PINK   lw LW pt 4  ps PS*1.05     # BBQ      square
set style line 2 lc rgb C_BLUE   lw LW pt 6  ps PS          # DiskANN  circle
set style line 3 lc rgb C_PURPLE lw LW pt 12 ps PS*1.25     # SPANN    diamond
set style line 4 lc rgb C_ORANGE lw LW pt 8  ps PS*1.1      # RaBitQ-SSD triangle

KX = 0.05; KS = 0.13; KG = 0.03
KEYL(tag,ls,y,s) = sprintf('set arrow %d from graph KX,%g to graph KX+KS,%g nohead ls %d front; set label %d "%s" at graph KX+KS+KG,%g left font ",%g" front', tag, y, y, ls, tag+1, s, y, 6.0)
KEYP(tag,ls,y) = sprintf('set label %d "" at graph KX+KS/2,%g point ls %d lw MLW front', tag, y, ls)

set multiplot
D = "equal_memory.dat"
eval RECALLAXIS
set xrange [0.93:0.998]
set xtics ("0.95" 0.95, "0.98" 0.98, "0.99" 0.99, "0.998" 0.998) offset 0,0.45
set logscale y; set yrange [10:2000]; set format y "10^{%L}"; set ytics 10,10 offset 0.3,0
unset mxtics; unset mytics
set xlabel "Recall\\@10" font ",7" offset 0,1.0

# (a) 25 % memory: DiskANN cannot run (its PQ codes alone exceed the budget)
eval PANEL(LM, PBOT, PW, PHX)
set title "25% memory" font ",7" offset 0,-0.75
set ylabel "QPS" font ",7" offset 1.2,0
eval KEYL(11, 1, 0.34, "BBQ");   eval KEYP(13, 1, 0.34)
eval KEYL(14, 3, 0.22, "SPANN"); eval KEYP(16, 3, 0.22)
eval KEYL(17, 4, 0.10, "RaBitQ-SSD"); eval KEYP(19, 4, 0.10)
plot D index "spann_p025" u 1:2 w l ls 3 notitle, D index "spann_p025" u 1:2 w p ls 3 lw MLW notitle, \
     D index "rabitq_p025" u 1:2 w l ls 4 notitle, D index "rabitq_p025" u 1:2 w p ls 4 lw MLW notitle, \
     D index "bbq_p025"   u 1:2 w l ls 1 notitle, D index "bbq_p025"   u 1:2 w p ls 1 lw MLW notitle
unset arrow; do for [t=11:19] { unset label t }

# (b) 50 % memory
eval PANEL(LM+PW+GM, PBOT, PW, PHX)
set title "50% memory" font ",7" offset 0,-0.75
unset ylabel
eval KEYL(11, 1, 0.46, "BBQ");     eval KEYP(13, 1, 0.46)
eval KEYL(14, 2, 0.34, "DiskANN"); eval KEYP(16, 2, 0.34)
eval KEYL(17, 3, 0.22, "SPANN");   eval KEYP(19, 3, 0.22)
eval KEYL(20, 4, 0.10, "RaBitQ-SSD"); eval KEYP(22, 4, 0.10)
plot D index "spann_p050"   u 1:2 w l ls 3 notitle, D index "spann_p050"   u 1:2 w p ls 3 lw MLW notitle, \
     D index "diskann_p050" u 1:2 w l ls 2 notitle, D index "diskann_p050" u 1:2 w p ls 2 lw MLW notitle, \
     D index "rabitq_p050"  u 1:2 w l ls 4 notitle, D index "rabitq_p050"  u 1:2 w p ls 4 lw MLW notitle, \
     D index "bbq_p050"     u 1:2 w l ls 1 notitle, D index "bbq_p050"     u 1:2 w p ls 1 lw MLW notitle
unset multiplot
