function [Xlvls,R,nsets] = mlnsubs(Xbg,Nmin)

fc = 1.4;
K = 10;
Xtmp = Xbg;
% Xlvls{1} = [xyb;xyi];
Xlvls{1} = Xbg;
nsets=true(size(Xlvls{1},1),1);
R = [];
count = 1;

while size(Xtmp,1) >= Nmin %boundary minimum
    dir = (mod(count-1,2)+1)*(-1)^(floor(count/2));

    [Xtmp] = nsubs(Xtmp,K,fc,dir);

    if size(Xtmp,1) >= Nmin
        Xlvls{end+1} = Xtmp;
        idres = ismember(Xlvls{end-1},Xtmp,'rows');
        R{end+1}.id = find(idres);
        R{end}.R = ones(sum(idres),1);
        nsets(:,end+1) = ismember(Xlvls{1},Xtmp,'rows');
    else
        break
    end
    count = count +1;
end

end