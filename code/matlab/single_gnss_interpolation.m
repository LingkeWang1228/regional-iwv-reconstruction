% gnss station temperature andd pressure interpolation from gird point
% vertical interpolation on single station

function [tem_gnss,pres_gnss]=single_gnss_interpolation(height_gnss,phi,height_met,P,T)

%%%%%%%%%%%%%%%%%%%%%%%%
% unit: tem(degree) and pres(hpa) and altitude: orthometric height(m)
% vertical correction based on regreesion
% if the distance is far and smooth like 100km, we do not consider the horizontal effects 
%%%%%%%%%%%%%%%%%%%%%%%%

L = 0.0065;% temperature lapse rate: (C/m)
R = 8.31447; % the universal gas constant (J/mol K)
g = 9.8063.*(1-10^(-7)*height_gnss).*(1-0.0026373*cos(2*phi))+5.9.*10^(-6).*(cos(2*phi))^2; % the gravitational parameter (m/s2)

pres_gnss = P*(1 - L*(height_gnss-height_met)./T)^(g./R);
tem_gnss = T - L*(height_gnss-height_met);
