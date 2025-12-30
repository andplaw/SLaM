function [L,I,R,ID] = mlin(Xlvls,Xb,L,I,R,ID)

    %%% Determine Interior on each Level
    [in,on] = inpolygon(Xlvls{1}(:,1),Xlvls{1}(:,2),Xb(:,1),Xb(:,2));
    ID.in{1} = and(in,~on);
    
    p = size(Xlvls,2);
    for i=1:p-1
        [in,on] = inpolygon(Xlvls{i+1}(:,1),Xlvls{i+1}(:,2),Xb(:,1),Xb(:,2));
        ID.in{i+1} = xor(in,on);
    end

    %%% Restrict Operators to Interior on each Level
    for j=1:size(L,2)
        if j>1
            R{j-1}.id = dict_newidx(dict_out(R{j-1}.id(ID.in{j},:)));
            R{j-1}.R = R{j-1}.R(ID.in{j},:);
        end

        dict_out = dictionary(horzcat(find(ID.in{j})',...
                                          find(~ID.in{j})'),...
                                  horzcat(find(ID.in{j})',...
                                          zeros(1,size(L{j}.A,1)-sum(ID.in{j}))));
        dict_newidx = dictionary(horzcat(find(ID.in{j})',...
                                          0),...
                                  horzcat(1:sum(ID.in{j}),...
                                          0));

        L{j}.id = dict_out(L{j}.id(ID.in{j},:));
        L{j}.id = dict_newidx(L{j}.id);
        L{j}.A = L{j}.A(ID.in{j},:);
        L{j}.A(L{j}.id==0) = 0;
        L{j}.id(L{j}.id==0) = 1;
        
        if j>1
            I{j-1}.id = dict_newidx(dict_out(I{j-1}.id(ID.in{j-1},:)));
            I{j-1}.I = I{j-1}.I(ID.in{j-1},:);
            I{j-1}.I(I{j-1}.id==0) = 0;
            I{j-1}.id(I{j-1}.id==0) = 1;
        end
    end

end