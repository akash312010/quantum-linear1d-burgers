function fk_export(f, outdir, name, P, S, extra)
%FK_EXPORT  Write a no-text vector PDF plus an overpic .tex file with every label pre-positioned.
%   fk_export(f, outdir, name, P, S, extra)
%     P(k) per axes: ax, xlabel, ylabel (LaTeX strings), panel (letter, '' for none),
%                    xtl / ytl (optional cellstr of tick labels; [] = automatic), leg (from fk_legend)
%     extra  optional cellstr of additional lines (e.g. '\qtxt[l]{50}{30}{slope 2}')
%   Output: <outdir>/<name>.pdf (graphics only, fixed page = canvas, no cropping)
%           <outdir>/<name>_overpic.tex (labels in overpic percent units = 1% of the longer side)
%           <outdir>/<name>.png (600 dpi preview of the no-text graphic)
if nargin < 6, extra = {}; end
f.Units = 'centimeters'; W = f.Position(3); H = f.Position(4); Lr = max(W, H);
pc = @(cm) 100 * cm / Lr;
pt = 0.03528;                       % cm per point
gt = 0.10;                          % gap between axis and tick numbers, cm
th = S.tick * pt; lh = S.lab * pt;  % text heights, cm
T = {};
for k = 1:numel(P)
    ax = P(k).ax; ax.Units = 'centimeters'; p = ax.Position;
    T{end + 1} = sprintf('  %% ---- panel %s ----', P(k).panel); %#ok<AGROW>
    % x tick numbers
    [xv, xs] = ticks(ax, 'X', getf(P(k), 'xtl'));
    for i = 1:numel(xv)
        T{end + 1} = sprintf('  \\qxt{%.2f}{%.2f}{%s}', pc(p(1) + frac(ax, 'X', xv(i)) * p(3)), pc(p(2) - gt), xs{i}); %#ok<AGROW>
    end
    % y tick numbers
    [yv, ys] = ticks(ax, 'Y', getf(P(k), 'ytl'));
    wmax = 0;
    for i = 1:numel(yv)
        T{end + 1} = sprintf('  \\qyt{%.2f}{%.2f}{%s}', pc(p(1) - gt), pc(p(2) + frac(ax, 'Y', yv(i)) * p(4)), ys{i}); %#ok<AGROW>
        wmax = max(wmax, vislen(ys{i}) * (0.56 + 0.16 * contains(ys{i}, '\qsci')) * th);  % \qsci{10}{-n} typesets wider (14 Dec)
    end
    % axis labels
    if ~isempty(getf(P(k), 'xlabel'))
        T{end + 1} = sprintf('  \\qxl{%.2f}{%.2f}{%s}', pc(p(1) + p(3) / 2), pc(p(2) - gt - th - 0.14), P(k).xlabel); %#ok<AGROW>
    end
    if ~isempty(getf(P(k), 'ylabel'))
        T{end + 1} = sprintf('  \\qyl{%.2f}{%.2f}{%s}', pc(p(1) - gt - wmax - 0.24 - lh / 2), pc(p(2) + p(4) / 2), P(k).ylabel); %#ok<AGROW>
    end
    % panel letter: outside the axes, top-left, aligned with the left edge of the y-axis label
    % (S.panel = 'inside' puts it inside the top-left corner instead)
    if ~isempty(getf(P(k), 'panel'))
        if isfield(S, 'panel') && strcmp(S.panel, 'inside')
            xp = p(1) + 0.12; yp = p(2) + p(4) - 0.10;
        else
            xp = p(1) - gt - wmax - 0.24 - lh; yp = p(2) + p(4) + lh + 0.12;
        end
        T{end + 1} = sprintf('  \\qpanel{%.2f}{%.2f}{%s}', pc(xp), pc(yp), P(k).panel); %#ok<AGROW>
    end
    % legend text
    lg = getf(P(k), 'leg');
    for i = 1:numel(lg)
        T{end + 1} = sprintf('  \\qleg{%.2f}{%.2f}{%s}', pc(lg(i).x), pc(lg(i).y), lg(i).txt); %#ok<AGROW>
    end
    % strip every MATLAB tick label: the PDF must contain no text
    ax.XTickLabel = {}; ax.YTickLabel = {};
end
for i = 1:numel(extra), T{end + 1} = ['  ' extra{i}]; end %#ok<AGROW>

if W <= 9, wid = '\columnwidth'; else, wid = '\textwidth'; end
hdr = {sprintf('%% %s_overpic.tex -- written by fk_export.m on %s', name, char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm'))), ...
       sprintf('%% Canvas %.1f x %.1f cm; overpic unit = 1%% of %.1f cm. Text sizes: \\qfigsizes{%g}{%g}.', W, H, Lr, S.tick, S.lab), ...
       '% Positions are computed from the MATLAB axes; adjust by eye with \qfiggrid if needed.', ...
       sprintf('\\begin{qfigure}[width=%s]{%s.pdf}', wid, name)};
txt = strjoin([hdr, T, {'\end{qfigure}'}], newline);
fid = fopen(fullfile(outdir, [name '_overpic.tex']), 'w'); fwrite(fid, txt); fclose(fid);
print(f, fullfile(outdir, [name '.pdf']), '-dpdf', '-vector');
print(f, fullfile(outdir, [name '.png']), '-dpng', '-r600');
end

function v = getf(s, fld)
if isfield(s, fld), v = s.(fld); else, v = []; end
end

function [v, s] = ticks(ax, A, custom)
lim = ax.([A 'Lim']); v = ax.([A 'Tick']); v = v(v >= lim(1) - eps(lim(1)) & v <= lim(2) + eps(lim(2)));
if ~isempty(custom), s = custom; return; end
islog = strcmp(ax.([A 'Scale']), 'log');
s = cell(size(v));
for i = 1:numel(v)
    e = log10(abs(v(i)));
    if islog && abs(e - round(e)) < 1e-9
        s{i} = sprintf('\\qsci{10}{%d}', round(e));
    else
        s{i} = strrep(sprintf('%g', v(i)), '-', '\ensuremath{-}');
    end
end
end

function r = frac(ax, A, x)
lim = ax.([A 'Lim']);
if strcmp(ax.([A 'Scale']), 'log'), r = (log10(x) - log10(lim(1))) / (log10(lim(2)) - log10(lim(1)));
else, r = (x - lim(1)) / (lim(2) - lim(1)); end
end

function n = vislen(s)
s = regexprep(s, '\\qsci\{([^}]*)\}\{([^}]*)\}', '$1$2');
s = regexprep(s, '\\[a-zA-Z]+', ''); s = regexprep(s, '[{}$]', '');
n = numel(s);
end
