% make_figure.m -- resources of one step and steps needed versus N, 14 Dec 2026.
% No text is drawn by MATLAB; all text comes from out/Fig_resources_overpic.tex (qfig.sty, 9 pt).
% Data: data/*.csv (see data/sources.json). (a)-(c): compiled Qiskit circuits (category 2); (d): matrix map (category 1).
% Only the current circuit is plotted. Run: matlab -batch "make_figure" from this folder.
clear; close all;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
addpath(fullfile(here, '..', '00_kit', 'matlab'));
D = fullfile(here, 'data'); O = fullfile(here, 'out'); if ~exist(O, 'dir'), mkdir(O); end
S = fk_style(); c = S.c; grey = [0.55 0.55 0.55];
rd = @(f) readtable(fullfile(D, f), 'TextType', 'string', 'Delimiter', ',');
name = 'Fig_resources';
L = @(ls, col, mk, mfc, txt) struct('ls', ls, 'color', col, 'marker', mk, 'mfc', mfc, 'txt', txt);

VR = rd('velocity_resources.csv'); RT = rd('routed.csv'); TK = rd('trotter_K_vs_N.csv');
vel = {["sine", "bump", "random"], ["tg", "vortex", "random"]};
vnm = {{'sine', 'bump', 'random'}, {'TG', 'vortex', 'random'}};
cv = {c.blue, c.red, c.green}; mk = {'o', 's', '^'};
m = struct('left', 1.75, 'right', 0.25, 'bottom', 1.15, 'top', 0.60, 'hgap', 2.0, 'vgap', 1.70);
[f, ax] = fk_layout(17.8, 12.6, 2, 2, m);
Lg = cell(1, 2);

% ---- (a), (b) CX count (identical for every velocity) and depth per velocity, 1D and 2D ----
for dim = 1:2
    g = ax(1, dim); set(g, 'YScale', 'log');
    s = sortrows(VR(VR.dim == dim & VR.velocity == vel{dim}(1), :), 'n');
    plot(g, s.n, s.cx, '-o', 'Color', c.black, 'MarkerFaceColor', c.black);
    E = L('-', c.black, 'o', c.black, 'CX, all velocities');
    for k = 1:3
        s = sortrows(VR(VR.dim == dim & VR.velocity == vel{dim}(k), :), 'n');
        plot(g, s.n, s.depth, ['--' mk{k}], 'Color', cv{k}, 'MarkerFaceColor', 'w');
        E = [E, L('--', cv{k}, mk{k}, 'w', ['depth, ' vnm{dim}{k}])]; %#ok<AGROW>
    end
    ns = unique(VR.n(VR.dim == dim));
    set(g, 'XLim', [min(ns) - 0.3, max(ns) + 0.3], 'XTick', ns', 'YLim', [10 2e5], 'YTick', 10 .^ (1:5));
    p = g.Position; Lg{dim} = fk_legend(g, E, 0.30, p(4) - 0.25, S, 1);
end

% ---- (c) heavy-hex routed CX divided by all-to-all CX (FakeFez coupling map, mean of three seeds) ----
cc = ax(2, 1); E = [];
for dim = 1:2
    for k = 1:3
        s = sortrows(RT(RT.dim == dim & RT.velocity == vel{dim}(k), :), 'n'); if isempty(s), continue; end
        ls = '-'; mf = cv{k}; if dim == 2, ls = '--'; mf = 'w'; end
        plot(cc, s.n, s.hh_cx_mean ./ s.a2a_cx, [ls mk{k}], 'Color', cv{k}, 'MarkerFaceColor', mf);
        E = [E, L(ls, cv{k}, mk{k}, mf, sprintf('%dD, %s', dim, vnm{dim}{k}))]; %#ok<AGROW>
    end
end
set(cc, 'XLim', [1.7 10.3], 'XTick', 2:10, 'YLim', [1 3.2], 'YTick', 1:0.5:3);
p = cc.Position; Lc = fk_legend(cc, E, p(3) - 4.9, 1.0, S, 2, 2.4);

% ---- (d) steps K for temporal error eps at T = 1 versus N, 1D (solid) and 2D (dashed) ----
d = ax(2, 2); set(d, 'XScale', 'log', 'YScale', 'log');
ev = [1e-2 1e-3 1e-4]; ce = {c.blue, c.red, c.green}; E = [];
for dim = 1:2
    for k = 1:3
        s = TK(TK.dim == dim & abs(TK.eps - ev(k)) < 1e-15, :); [~, iu] = unique(s.N); s = sortrows(s(iu, :), 'N');
        ls = '-'; mf = ce{k}; if dim == 2, ls = '--'; mf = 'w'; end
        plot(d, s.N, s.K, [ls 'o'], 'Color', ce{k}, 'MarkerFaceColor', mf);
        if dim == 1, E = [E, L('-', ce{k}, 'o', ce{k}, sprintf('$\\epsilon_{\\rm tar}{=}10^{%d}$', round(log10(ev(k)))))]; end %#ok<AGROW>
    end
end
Ng = [16 512]; plot(d, Ng, 25 * Ng / 16, '-', 'Color', grey, 'LineWidth', 0.8);
set(d, 'XLim', [12 680], 'XTick', [16 64 256], 'YLim', [20 2e5], 'YTick', 10 .^ (2:5));
E = [E, L('-', c.black, 'o', c.black, '1D'), L('--', c.black, 'o', 'w', '2D')];
p = d.Position; Ld = fk_legend(d, E, 0.30, p(4) - 0.25, S, 1);

P = struct('ax', {ax(1, 1), ax(1, 2), cc, d}, ...
    'xlabel', {'$n_q$', '$n_q$ (per axis)', '$n_q$ (per axis)', '$N$'}, ...
    'ylabel', {'count per step', 'count per step', 'routed CX / CX', 'steps $K$'}, ...
    'panel', {'a', 'b', 'c', 'd'}, 'xtl', {[], [], [], {'16', '64', '256'}}, 'ytl', {[], [], [], []}, ...
    'leg', {Lg{1}, Lg{2}, Lc, Ld});
fk_export(f, O, name, P, S, {});
close(f);

X = fullfile(D, [name '_data.xlsx']); if exist(X, 'file'), delete(X); end
writetable(VR, X, 'Sheet', 'a_b_velocity_resources');
writetable(RT, X, 'Sheet', 'c_routed');
writetable(TK, X, 'Sheet', 'd_steps_K');
Rs = rd('fig10_resources.csv'); writetable(Rs(Rs.variant == "new", :), X, 'Sheet', 'components_current_step');
disp('done');
