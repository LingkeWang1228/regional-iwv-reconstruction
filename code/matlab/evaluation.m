function [Compare_Matrix,mbe,rmse,correlation]=evaluation(MatrixTRP,radiosonde_iwv)

% GNSS IWV: MatrixTRP(:,3)
% Radiosonde IWV: radiosonde_iwv(:,3)

Compare_Matrix = intersect(MatrixTRP(:,1:2),radiosonde_iwv(:,1:2),'rows');

for ic=1:size(Compare_Matrix,1)
    
    gnss_p = find(MatrixTRP(:,1)==Compare_Matrix(ic,1) & MatrixTRP(:,2)==Compare_Matrix(ic,2));
    radio_p = find(radiosonde_iwv(:,1)==Compare_Matrix(ic,1) & radiosonde_iwv(:,2)==Compare_Matrix(ic,2));
    Compare_Matrix(ic,3) = MatrixTRP(gnss_p,3);
    Compare_Matrix(ic,4) = radiosonde_iwv(radio_p,3);
    
end


% calculate MBE AND RMSE
diff = Compare_Matrix(:,3)-Compare_Matrix(:,4);
mbe = sum(diff)./(length(diff));
rmse = sqrt(sum(diff.^2)./(length(diff))); % measures the average magnitude of the error. 
correlation = corrcoef(Compare_Matrix(:,3),Compare_Matrix(:,4));
