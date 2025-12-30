function [u] = mlvcyc(u,f,L,I,R,ID,nu1,nu2)


p = size(L,2);
e = cell(1,p); 
r = cell(1,p);
Lp = sparse(repmat(1:size(L{p}.id,1),1,size(L{p}.A,2)),L{p}.id,L{p}.A,size(L{p}.id,1),size(L{p}.id,1));


%Pre-smoothing
% u = relax_scheme(u,f,L{1}.A,nu1);
u = relax_scheme(u,f,L{1}.A,L{1}.id,nu1);

%Compute and restrict defect/residual
% r{2} = f(R{1}.id,1)-L{1}.A(R{1}.id,:)*u;%Compute defect/residual
r{2} = f(R{1}.id,1)-sum(L{1}.A(R{1}.id,:).*u(L{1}.id(R{1}.id,:)),2);%Compute defect/residual

for j=2:p-1
    %Pre-smoothing
    % e{j} = relax_scheme(r{j}*0,r{j},L{j}.A,nu1);
    e{j} = relax_scheme(r{j}*0,r{j},L{j}.A,L{j}.id,nu1);

    %Compute and restrict defect/residual
    % r{j} = r{j}-L{j}.A*e{j}; %Compute defect/residual
    r{j} = r{j}-sum(L{j}.A.*e{j}(L{j}.id),2); %Compute defect/residual
    r{j+1} = r{j}(R{j}.id); %Restrict defect/residual
end
%Compute coarse grid solution by direct solver
e{p} = Lp\r{p};

for j=p-1:-1:2
    %Interpolate the correction
    e{j} = e{j} + sum(I{j}.I.*e{j+1}(I{j}.id),2);

    %Post-smoothing
    % e{j} = relax_scheme(e{j},r{j},L{j}.A,nu2);
    e{j} = relax_scheme(e{j},r{j},L{j}.A,L{j}.id,nu2);
end

%Interpolate the correction
u = u + sum(I{1}.I.*e{2}(I{1}.id),2);

%Post-smoothing
% u = relax_scheme(u,f,L{1}.A,nu2);
u = relax_scheme(u,f,L{1}.A,L{1}.id,nu2);

end