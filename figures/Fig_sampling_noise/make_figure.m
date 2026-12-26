% make_figure.m -- finite-shot sampling and noise models, 14 Dec 2026.
% No text is drawn by MATLAB; all text comes from out/Fig_sampling_noise_overpic.tex (qfig.sty, 9 pt).
% Data: data/*.csv (see data/sources.json). (a): exact statevector sampling (category 2); (b): generic
% depolarizing noise in Aer; (c),(d): Aer with IBM calibration-snapshot models (category 3). No hardware run.
% Only the current circuit (variant A_mux) is plotted. Run: matlab -batch "make_figure" from this folder.
clear; close all;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
addpath(fullfile(here, '..', '00_kit', 'matlab'));
D = fullfile(here, 'data'); O = fullfile(here, 'out'); if ~exist(O, 'dir'), mkdir(O); end
S = fk_style(); c = S.c;
rd = @(f) readtable(fullfile(D, f), 'TextType', 'string', 'Delimiter', ',');
name = 'Fig_sampling_noise';
L = @(ls, col, mk, mfc, txt) struct('ls', ls, 'color', col, 'marker', mk, 'mfc', mfc, 'txt', txt);
lite = @(col) 0.45 * col + 0.55;

Si = rd('fig9_shots_ideal.csv'); Sn = rd('fig9_shots_noise.csv');
Rn = rd('caseA_noise_metrics.csv'); Rn = Rn(Rn.variant == "A_mux", :); Ref = rd('noise_reference.csv');
cf = {"tg", "8x8", c.red, 'o', 'TG $8^2$'; "tg", "16x16", c.blue, 'o', 'TG $16^2$'; "vortex", "16x16", c.green, 's', 'vortex $16^2$'};
m = struct('left', 1.75, 'right', 0.25, 'bottom', 1.15, 'top', 0.60, 'hgap', 2.0, 'vgap', 1.70);
[f, ax] = fk_layout(17.8, 12.6, 2, 2, m);

% ---- (a) TVD of the sampled final distribution vs shots ----
a = ax(1, 1); set(a, 'XScale', 'log', 'YScale', 'log'); E = [];
for k = 1:3
    s = sortrows(Si(Si.velocity == cf{k, 1} & Si.grid == cf{k, 2}, :), 'shots'); mf = cf{k, 3}; if cf{k, 1} == "vortex", mf = 'w'; end
    errorbar(a, s.shots, s.tvd_mean, s.tvd_std, ['-' cf{k, 4}], 'Color', cf{k, 3}, 'MarkerFaceColor', mf, 'CapSize', 2);
    if cf{k, 1} == "tg", plot(a, s.shots, s.bound, ':', 'Color', cf{k, 3}, 'LineWidth', S.lw + 0.2); end
    E = [E, L('-', cf{k, 3}, cf{k, 4}, mf, cf{k, 5})]; %#ok<AGROW>
end
set(a, 'XLim', [7e2 1.4e5], 'XTick', 10 .^ (3:5), 'YLim', [5e-3 0.4], 'YTick', [1e-2 1e-1]);
E = [E, L(':', c.black, '', 'none', 'bound')];
p = a.Position; La = fk_legend(a, E, p(3) - 2.0, p(4) - 0.25, S, 1);

% ---- (b) TVD vs two-qubit depolarizing probability (generic noise, Aer) ----
b = ax(1, 2); set(b, 'XScale', 'log');
for k = 1:3
    s = sortrows(Sn(Sn.velocity == cf{k, 1} & Sn.grid == cf{k, 2}, :), 'p2'); mf = cf{k, 3}; if cf{k, 1} == "vortex", mf = 'w'; end
    errorbar(b, s.p2, s.tvd_mean, s.tvd_std, ['-' cf{k, 4}], 'Color', cf{k, 3}, 'MarkerFaceColor', mf, 'CapSize', 2);
    plot(b, [7e-4 3e-2], s.tvd_uniform(1) * [1 1], ':', 'Color', cf{k, 3});
end
set(b, 'XLim', [7e-4 3e-2], 'XTick', [1e-3 1e-2], 'YLim', [0 0.45], 'YTick', 0:0.1:0.4);

% ---- (c) TVD per IBM calibration snapshot, Fourier and position readout ----
be = ["Fez", "Marrakesh", "Torino", "Brisbane"]; M = zeros(4, 2); Ac = M; Es = zeros(4, 1); Tu = [0 0];
for i = 1:4
    for j = 1:2
        bs = ["fourier", "position"]; r = Rn(Rn.backend == be(i) & Rn.basis == bs(j), :);
        M(i, j) = r.tvd_noisy(1); Ac(i, j) = r.acceptance_noisy(1); Tu(j) = r.tvd_target_vs_uniform(1);
    end
    Es(i) = Rn.esp_proxy(Rn.backend == be(i) & Rn.basis == "fourier");
end
cc = ax(2, 1);
bb = bar(cc, M, 'grouped', 'EdgeColor', 'none', 'BarWidth', 0.8); bb(1).FaceColor = c.blue; bb(2).FaceColor = lite(c.blue);
plot(cc, [0.5 4.5], Tu(1) * [1 1], ':', 'Color', c.black); plot(cc, [0.5 4.5], Tu(2) * [1 1], '--', 'Color', c.grey);
set(cc, 'XLim', [0.5 4.5], 'XTick', 1:4, 'YLim', [0 1.0], 'YTick', 0:0.2:1);
p = cc.Position;
Lc = fk_legend(cc, [L('-', c.blue, '', 'none', 'Fourier'), L('-', lite(c.blue), '', 'none', 'position'), ...
                    L(':', c.black, '', 'none', 'uniform, Fourier'), L('--', c.grey, '', 'none', 'uniform, position')], ...
               0.30, p(4) - 0.25, S, 2, 2.2);

% ---- (d) post-selection acceptance and ESP proxy per snapshot ----
d = ax(2, 2);
bd = bar(d, Ac, 'grouped', 'EdgeColor', 'none', 'BarWidth', 0.8); bd(1).FaceColor = c.blue; bd(2).FaceColor = lite(c.blue);
plot(d, [0.5 4.5], Ref.P_ref(1) * [1 1], '--', 'Color', c.black);
plot(d, 1:4, Es, '-d', 'Color', c.red, 'MarkerFaceColor', c.red);
set(d, 'XLim', [0.5 4.5], 'XTick', 1:4, 'YLim', [0 1.25], 'YTick', 0:0.25:1);
p = d.Position;
Ld = fk_legend(d, [L('-', c.blue, '', 'none', 'Fourier'), L('-', lite(c.blue), '', 'none', 'position'), ...
                   L('--', c.black, '', 'none', 'exact $P$'), L('-', c.red, 'd', c.red, 'ESP proxy')], 0.30, p(4) - 0.22, S, 2, 2.2);

bn = {'Fez', 'Marrakesh', 'Torino', 'Brisbane'};
P = struct('ax', {a, b, cc, d}, ...
    'xlabel', {'shots $N_s$', '$p_2$', 'calibration snapshot', 'calibration snapshot'}, ...
    'ylabel', {'TVD', 'TVD', 'TVD', 'probability'}, ...
    'panel', {'a', 'b', 'c', 'd'}, 'xtl', {[], [], bn, bn}, 'ytl', {[], [], [], {'0', '0.25', '0.5', '0.75', '1'}}, ...
    'leg', {La, [], Lc, Ld});
fk_export(f, O, name, P, S, {});
close(f);

X = fullfile(D, [name '_data.xlsx']); if exist(X, 'file'), delete(X); end
writetable(Si, X, 'Sheet', 'a_shots_ideal'); writetable(Sn, X, 'Sheet', 'b_depolarizing');
writetable(Rn, X, 'Sheet', 'c_d_ibm_snapshots'); writetable(Ref, X, 'Sheet', 'd_exact_reference');
disp('done');
