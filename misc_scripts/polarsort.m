function [xydata,sortIdx] = polarsort(data,type)

xydata = data;
data(:,1) = data(:,1) - mean(data(:,1));
data(:,2) = data(:,2) - mean(data(:,2));

% Convert to polar coordinates
rad = cart2pol(data(:,1), data(:,2));
radWrapped = mod(rad,2*pi);
radWrapped(radWrapped==0 & rad>0) = 2*pi;

if type == 0
    [~, sortIdx] = sort(radWrapped, 'descend');
elseif type == 1
    [~, sortIdx] = sort(radWrapped, 'ascend');
end

xydata(:,1) = xydata(sortIdx,1);
xydata(:,2) = xydata(sortIdx,2);

% figure
% for i=1:numel(sortIdx)
%     plot(xydata(i,1),xydata(i,2),'go')
%     drawnow
%     hold on
%     axis equal
% end

end