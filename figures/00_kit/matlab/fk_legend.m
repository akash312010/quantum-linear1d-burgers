function L = fk_legend(ax, E, x0, y0, S, ncol, colw)
%FK_LEGEND  Draw legend KEYS only (line + marker samples, no text) inside axes ax.
%   L = fk_legend(ax, E, x0, y0, S, ncol, colw)
%     E      struct array, one per entry: ls (line style, '' for none), color, marker ('' none),
%            mfc (marker face colour or 'none'), txt (LaTeX text written later by overpic)
%     x0, y0 top-left of the first key, in cm from the axes' lower-left corner
%     ncol   number of columns (default 1); colw column width in cm (default 2.2)
%   Returns L(k).x, L(k).y (figure cm, where the text starts) and L(k).txt, for fk_export.
if nargin < 6 || isempty(ncol), ncol = 1; end
if nargin < 7 || isempty(colw), colw = 2.2; end
f = ancestor(ax, 'figure'); ax.Units = 'centimeters'; p = ax.Position;
oa = axes(f, 'Units', 'centimeters', 'Position', p, 'Visible', 'off', 'XLim', [0 p(3)], ...
    'YLim', [0 p(4)], 'HitTest', 'off', 'Clipping', 'off'); hold(oa, 'on');
dy = 1.35 * S.tick * 0.03528;  % row spacing, cm
kl = 0.55;                      % key length, cm
nrow = ceil(numel(E) / ncol);
L = struct('x', {}, 'y', {}, 'txt', {});
for k = 1:numel(E)
    c = ceil(k / nrow); r = k - (c - 1) * nrow;
    xk = x0 + (c - 1) * colw; yk = y0 - (r - 1) * dy;
    e = E(k);
    if ~isempty(e.ls)
        plot(oa, [xk xk + kl], [yk yk], e.ls, 'Color', e.color, 'LineWidth', S.lw, 'Clipping', 'off');
    end
    if ~isempty(e.marker)
        plot(oa, xk + kl / 2, yk, e.marker, 'Color', e.color, 'MarkerFaceColor', e.mfc, ...
            'MarkerSize', S.ms + (e.marker == 's') * 1.0, 'LineStyle', 'none', 'Clipping', 'off');
    end
    L(end + 1) = struct('x', p(1) + xk + kl + 0.15, 'y', p(2) + yk, 'txt', e.txt); %#ok<AGROW>
end
end
