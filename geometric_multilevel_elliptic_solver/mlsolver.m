function [u,i,relres,usave] = mlsolver(u,f,L,I,R,ID,nu1,nu2,tol,imax)

%%% Initialize
usave = zeros(imax,size(u,1));
r = zeros(1,imax);

%%% Preallocate 
i=0;
r(1) = norm(f-sum(L{1}.A.*u(L{1}.id),2)); %norm(f-L{1}.A*u); %
r0 = r(1);
rtol = tol*r0;

%%% V-Cycle
while i < imax && r(end) > rtol
    i = i + 1;

    u = mlvcyc(u,f,L,I,R,ID,nu1,nu2); %ml-cycles 1 -> size(L,2)
    rnorm2 = norm(f-sum(L{1}.A.*u(L{1}.id),2)); %norm(f-L{1}.A*u); %
    r(i) = rnorm2;
    usave(i,:) = u';
end

%%% Backmatter
relres = r./r0;
usave = usave(1:i,:)';
clear mlvcyc
end



