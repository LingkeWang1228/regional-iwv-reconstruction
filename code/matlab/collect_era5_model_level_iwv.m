function data_mat = collect_era5_model_level_iwv(input_dir)
% Reconstruct ERA5 IWV from the archived model-level MAT exports.
% Input arrays are stored as 'num'. Time rows encode [year, day of year, hour].
% Output columns: longitude, latitude, time row, layer matrix, IWV (kg/m^2).
% See the README for the legacy level table and array convention.

%% obtain basic infos : lat lon layer time
path_era5_lat_ml = fullfile(input_dir, 'lat_ml.mat');
lat_ml = load(path_era5_lat_ml);
lat_ml_value = lat_ml.num;% units = 'degrees_north'

path_era5_lon_ml = fullfile(input_dir, 'lon_ml.mat');
lon_ml = load(path_era5_lon_ml);
lon_ml_value = lon_ml.num;% units = 'degrees_east'

path_era5_layer_ml = fullfile(input_dir, 'layer_ml.mat');
layer_ml = load(path_era5_layer_ml);
layer_ml_value = layer_ml.num;

path_era5_time_ml = fullfile(input_dir, 'Time_ml.mat');
time_ml = load(path_era5_time_ml);
time_ml_value = time_ml.num;
time_change = time_ml_value;

%% obatin model level data height (137 layer)
height_model_filename = 'height_table.csv';
path_height_model = fullfile(input_dir, height_model_filename);
layer_height = csvread(path_height_model,61,0);    
% Column 1 and Column 7
% n	a[Pa] b	ph[hPa]	pf[hPa]	Geopotential_Altitude[m] Geometric_Altitude[m]	Temperature[K]	Density[kg/m^3]

%% obtain geopotential on single 1 level (calculated from python)
% time 168, layer:78 latitude:25, longitude:49
% [layer lat lon]
path_era5_gp_ml = fullfile(input_dir, 'gp_on_ml.mat');
gp_ml = load(path_era5_gp_ml);
gp_ml_value = gp_ml.num;% units = 'm**2 s**-2' and dependent on location, independent on time 
gp_height_ml = gp_ml_value./9.80665;
altitude_ml = gp_height_ml.*6371229./(6371229.-gp_height_ml);
% This geometric height is relative to the geoid

path_era5_lnsp_ml = fullfile(input_dir, 'lnsp_ml.mat');
lnsp_ml = load(path_era5_lnsp_ml);
lnsp_ml_value = lnsp_ml.num; % units = ''

%% obtain the temperature and specific humidity on model levels
% (from layer 60 to layer 137) height: from surface to 16km
% size: 168 78 25 49
% time 168, layer:78 latitude:25, longitude:49
path_era5_sh_ml = fullfile(input_dir, 'spe_hum_ml.mat');
sh_ml = load(path_era5_sh_ml);
sh_ml_value = sh_ml.num;% units = 'kg kg**-1'
path_era5_tem_ml = fullfile(input_dir, 'Tem_ml.mat');
tem_ml = load(path_era5_tem_ml);% units = 'K'
tem_ml_value = tem_ml.num;

%% obtain the geopotential and logarithm of surface pressure (lnsp) on surface

mat2=[];
i_count=1;
for lon_i = 1:length(lon_ml_value)
    for lat_i = 1:length(lat_ml_value)
        for time_i = 1:size(time_change,1)
            mat2(i_count,1) = lon_ml_value(lon_i);
            mat2(i_count,2) = lat_ml_value(lat_i);
            mat2(i_count,3) = time_change(time_i,1); 
            mat2(i_count,4) = time_change(time_i,2); 
            mat2(i_count,5) = time_change(time_i,3); 
            mat2(i_count,6) = exp(lnsp_ml_value(time_i,lat_i,lon_i));% surface pressure, unit: pa
            i_count = i_count +1;
        end
    end
end

%% distribute metro data
data_mat = {};
i_count=1;
layer_length = length(layer_ml_value);
for lon_i = 1:length(lon_ml_value)
    for lat_i = 1:length(lat_ml_value)
        for time_i = 1:size(time_change,1)
            data_mat{i_count,1}=lon_ml_value(lon_i);
            data_mat{i_count,2}=lat_ml_value(lat_i);
            data_mat{i_count,3}=time_change(time_i,:);
            tem_time = tem_ml_value(time_i,:,lat_i,lon_i);
            sh_time = sh_ml_value(time_i,:,lat_i,lon_i);
            sp=mat2(i_count,6);
            
            Metro = zeros(layer_length, 6);
            Metro(:,1) = layer_height(:,1); % number of layer
            Metro(:,2) = altitude_ml(:,lat_i,lon_i); % layer heights
            Metro(:,3) = layer_height(:,2)+layer_height(:,3)*sp; % pressure half level (pa)            
            Metro(:,4) = reshape(tem_time,[layer_length 1]); % temperature (K)            
            Metro(:,5) = reshape(sh_time,[layer_length 1]); % specific humidity (kg/kg)

            for i_metro = 1: size(Metro, 1)-1
                
                tem = Metro(i_metro,4)-273.15; % unit: degreee
                pres = (Metro(i_metro,3)+Metro(i_metro+1,3))./2; % pa
                specific_humidity = Metro(i_metro,5); % unit: dimensionless
                
                % calculate IWV by using L137 model definition height and pressure
                % Full scale accuracy means that wherever you are reading within the scale, the error is the same
                
                % ph, t, sh calculate water vapour

                ep = 0.263*pres*specific_humidity*6.1094; % pa
                md = 0.0289644;
                R_con = 8.31432;
                delta_height = Metro(i_metro,2)-Metro(i_metro+1,2);% delta_height
                Metro(i_metro,6)= md.*delta_height.*0.622.*ep./(R_con.*(tem+273.15));% water vapour in each layer, unit kg.m-2
                
            end
            data_mat{i_count,4} = Metro;
            data_mat{i_count,5} = sum(Metro(:,6));
            i_count = i_count + 1;
        end
    end
end
% data_mat: lon lat time metro_mat
% metro_mat: layer_number height temperature specific_humidity
end
