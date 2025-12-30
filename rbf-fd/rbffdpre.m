function [L0,ID0] = rbffdpre(Xbg,Xb,rbf_set)

GPU = 0;

%%% Calculate operator on whole node set
%%%     no distinction between interior and near-boundary nodes
[in,on] = inpolygon(Xbg(:,1),Xbg(:,2),Xb(:,1),Xb(:,2));
in = xor(in,on);


xyi = Xbg(in,:);
Xd = [Xb;xyi];

% Fine low, coarse high (new)
ID0.in{1} = true(size(Xd,1),1);
ID0.in{1}(ismember(Xd,Xb,'rows')) = false;

rbf_set.op = 'D'; %Type of operators - 'D' for differential and 'I' for interpolation
if GPU == 1
    D = rbffd_gpu_weights(Xd,Xd,rbf_set);
else
    D = rbffd_cpu_weights(Xd,Xd,rbf_set);
end

A = D.L;
A(~ID0.in{1},:) = 0;%
A(~ID0.in{1},1) = 1;%Dirichlet boundaries assumed at all boundary nodes!

% A = sparse(repmat(D.id(:,1),1,size(D.L,2)),D.id,A,size(D.id,1),size(D.id,1));
% A = sparse(repmat(1:size(D.id,1),1,size(A,2)),D.id,A,size(D.id,1),size(Xlvls{1},1));
% A = sparse(D.id1,D.id2,reshape(A',[],1),size(Xlvls{1},1),size(Xlvls{1},1));

disp('Dirichlet BCs assumed on all boundaries in current implementation')
L0.A = A;
L0.id = D.id;
L0.id1 = D.id1;
L0.id2 = D.id2;

end