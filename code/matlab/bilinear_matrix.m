function [expanded_matrix] = bilinear_matrix (original_matrix)

% 定义扩充倍数
scale_factor = 25;

% 获取原始矩阵的大小
[rows, cols, depth] = size(original_matrix);

% 定义扩充后的大小
new_rows = ((rows-1) * scale_factor)+1;
new_cols = ((cols-1) * scale_factor)+1;

% 构建扩充后的行列坐标
new_row_indices = linspace(1, rows, new_rows);
new_col_indices = linspace(1, cols, new_cols);

% 扩充前两个维度
expanded_matrix = zeros(new_rows, new_cols, depth);

% 对每个切片执行双线性内插
for k = 1:depth
    expanded_matrix(:,:,k) = interp2(original_matrix(:,:,k), new_col_indices, new_row_indices', 'linear');
end

