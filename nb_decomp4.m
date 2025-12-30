function [R] = nb_decomp4(layers_nbi,Xin,Xb,rbf_set)

    % This function performs domain decomposition and generates
    % near-boundary and boundary node indices for a given set of points.
    %
    % Inputs:
    %   Nb: Number of boundary points
    %   layers_nbi: Number of layers for nearfield decomposition (interior)
    %   Xin: Interior points
    %   Xb: Boundary points
    %   rbf_set: Structure containing RBF parameters
    %
    % Outputs:
    %   R: Logical array indicating nearfield and interior nodes

    % figure
    % plot(Xb(:,1),Xb(:,2),'or'), hold on
    % plot(Xin(:,1),Xin(:,2),'.b')
    
    NN = ceil(rbf_set.nrat*(rbf_set.poly+1)*(rbf_set.poly+2)/2);
    layer_NN_max = 6; %limits the size of the layers. 
    % 6 NN nodes corresponds to layers which are one node thick
    % layer_factor = ceil((-1+sqrt(1+4*2*NN/6))/2); %when the user prescribes
    % % some number of layers, it should be related to how big the RBF
    % % stencils are, so that each layer adds one stencil's worth of nodes

    % Find nearest neighbors among interior points for each boundary point
    [id_b, ~] = knnsearch(Xin,Xb,"K",NN); 
    % Find nearest neighbors among interior points for each interior point
    id_in = knnsearch(Xin,Xin,"K",NN);
    
    Nin = size(Xin,1);

    %%%% Decompose interior

    R(:,1) = false([Nin,1]); %initialize nearfield
    R(id_b(:),1) = true; %set nb to those int nodes in bdry node stencils
    R(:,2) = ~R(:,1); %create core domain

    %create overlap between core and near-boundary domains
    for j= 1:layers_nbi
        %add nodes in stencils of all near-boundary nodes
        adj_nodes = unique(id_in(R(:,1),1:layer_NN_max));
        R(adj_nodes,1) = true;
    end
end