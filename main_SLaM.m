function main_SLaM
    % Main driver for the Schwarz-Lagrange-Multi-level method
    
    bool_hpc = 0;

    % Initialize settings and dependencies
    config = initialize_settings();
    
    % Solve the PDE problem using the configured setup
    results = config.results;

    if bool_hpc
        delete(gcp('nocreate'))
        % Start Pool
        c = parcluster;
        sz = str2num(getenv('SLURM_CPUS_PER_TASK'))-1;
        if isempty(sz)
            sz = maxNumCompThreads-1;
        end
        p = c.parpool(sz);

        parfor ix=1:prod(config.iterations)
            results(ix) = solve_with_schwarz(config,config.iter(ix));
        end

    else

        for ix=1:prod(config.iterations)
            results(ix) = solve_with_schwarz(config,config.iter(ix));
        end

    end

    % Handle results (e.g., plotting, saving)
    handle_results(config, results)

end

function config = initialize_settings()
    % Encapsulates settings initialization as a pure function
    
    % Add paths for required dependencies
    paths = {
        'geometric_multilevel_elliptic_solver', ...
        'misc_scripts', ...
        'rbf-fd', ...
        'domain_decomp'
    };
    cellfun(@(x) addpath(genpath(x)), paths);
    
    % Set graphical defaults
    set_graphical_defaults();
    
    % Configure general settings
    config = struct();

    config.filePath = ".\results\";  % Specify desired file path here
    config.useGPU = true;

    config.bool_plot = false;
    config.bool_plot2 = false;
    config.bool_save = false;

    config.bool_plot_results = true;
    config.bool_save_plot_results = false;
    config.bool_save_results = false;
    config.bool_eps = false;

    config.bool_fig_vis = true;
    config.bool_fig_close = false;

    % PDE-specific settings
    % config.PDE.usol = @(x,y) 2*exp(-sqrt((x(:)-0.5).^2+(y(:)-0.5).^2)/0.01);
    % config.PDE.frhs = @(x,y) 200*exp(-100*sqrt((x(:)-0.5).^2+(y(:)-0.5).^2)).*(100*sqrt((x(:)-0.5).^2+(y(:)-0.5).^2)-1)./sqrt((x(:)-0.5).^2+(y(:)-0.5).^2);
    
    % config.PDE.usol = @(x,y) cos(x).*sin(y);
    % config.PDE.frhs = @(x,y) cos(x).*sin(y).*-2.0;
    
    config.PDE.usol = @(x,y) sin(y.*x).^3 + log(x.^2 + y + 1); 
    config.PDE.frhs = @(x,y) 2./(x.^2 + y + 1) - 4*x.^2./(x.^2 + y + 1).^2 - 1./(x.^2 + y + 1).^2 - 3*x.^2.*sin(x.*y).^3 + 6*x.^2.*sin(x.*y).*cos(x.*y).^2 - 3*y.^2.*sin(x.*y).^3 + 6*y.^2.*sin(x.*y).*cos(x.*y).^2;
    config.PDE.gbdry_grad = @(x,y) [(2*x)./(1 + x.^2 + y) + 3*y.*cos(x.*y).*sin(x.*y).^2, 1./(1 + x.^2 + y) + 3*x.*cos(x.*y).*sin(x.*y).^2];
    config.PDE.str_bdry = 'Dirichlet'; %'Neumann'; %'Mixed'; %
    
    % config.PDE.usol = @(x,y) x.^2; 
    % config.PDE.frhs = @(x,y) 2+0.*x;
    % config.PDE.gbdry_grad = @(x,y) [2.*x, 0.*x];
    % config.PDE.str_bdry = 'Neumann'; %'Dirichlet'; %'Mixed'; %

    %Domain settings
    config.domain.Lx = 1;
    config.domain.Ly = 1;

    %RBF-FD settings
    config.rbf_set.poly = NaN;  %Appended polynomial order
    config.rbf_set.nrat = 2.5;    %Ratio of nodes to polynomial order
    config.rbf_set.PHS = 3;     %Poly-Harmonic Spline order
    config.rbf_set.op = "D";    %"D"ifferential or "I"dentity

    %%% Solver tolerances
    config.solver.tol_mlvl = 1e-14;
    config.solver.tol_res = 1e-10;
    config.solver.iter_max = 350;

    %Test settings
    config.test.shapes = [1,2]; %1-square; 2-butterfly
    config.test.polys = 2:2:8;
    config.test.nnums = round(1./logspace(-1.6,-3,40)); %round(1./logspace(-1.5,-3,30));
    config.test.hs = 1./config.test.nnums;
    
    %%% Near-boundary Subdomain Settings
    config.test.layers_nbis = 1;


    %------------------------------------------------------------------
    %%% Initialization
    config.results(size(config.test.layers_nbis,2),...
            size(config.test.shapes),...
            size(config.test.polys),...
            size(config.test.nnums)) = struct('max_err_ud',[],...
                                              'max_res_ud',[],...
                                              'elapsedTimes',[],...
                                              'errs_conv',[],...
                                              'ress_conv',[],...
                                              'iters',[],...
                                              'Nins',[], ...
                                              'conv_failed',[]);
    config.iterations = size(config.results);
    
    config.iter(prod(config.iterations)) = struct;
    for ix=1:prod(config.iterations)
        
        [config.iter(ix).ilayers_nbi,...
         config.iter(ix).ishape,...
         config.iter(ix).ipoly,...
         config.iter(ix).innum]=ind2sub(config.iterations,ix);

        config.iter(ix).layers_nbi = config.test.layers_nbis(config.iter(ix).ilayers_nbi);
        config.iter(ix).shape = config.test.shapes(config.iter(ix).ishape);
        config.iter(ix).poly = config.test.polys(config.iter(ix).ipoly);
        config.iter(ix).nnum = config.test.nnums(config.iter(ix).innum);

    end

    unitTest_configNeumann(config)
end

function set_graphical_defaults()
    % Encapsulates graphical defaults as a pure function
    % groot = get(groot, 'factory');
    set(groot, 'defaultLineMarkerSize', 12);
    set(groot, 'defaultLineLineWidth', 1.5);
    set(groot, 'defaultAxesFontSize', 16);
    set(groot, 'DefaultAxesFontWeight', 'bold');
    set(groot, 'defaultAxesTitleFontSizeMultiplier', 1.33);
    set(groot, 'defaultAxesTitleFontWeight', 'bold');
end

function domain = setup_domain(domain,nnums,innum,shape)
    
    % Set background domain parameters
    domain.nnum = nnums(innum);
    ninit = domain.nnum;
    dotmax = 1e7;
    domain.dx = 1/domain.nnum;
    radii = @(x) domain.dx;
    bnd_fact = 5;

    % Build background node set
    domain.Xbkgd = node_drop([0-bnd_fact*domain.dx domain.Lx+bnd_fact*domain.dx 0-bnd_fact*domain.dx domain.Ly+bnd_fact*domain.dx], ninit, dotmax, radii);
    % Nbkgd = size(Xbkgd,1);
    
    % Build boundary node set
    if shape == 1
        % Square
        [x,y] = meshgrid(linspace(0,domain.Lx,domain.nnum),linspace(0,domain.Ly,domain.nnum));
        Xb = [x(:) y(:)];
        bnd = any(Xb==0 | Xb==domain.Lx | Xb==domain.Ly,2); %boundary node specification
        Xb = Xb(bnd,:);
        [Xb,~] = polarsort(Xb,1);

    elseif shape == 2
        % Butterfly
        butterfly_r = @(t) 1.25*1/2*1/4*(2+sin(2*t)-0.01*cos(5*t-pi/2)+0.63*sin(6*t-0.1));
        theta = linspace(0,2*pi,4*domain.nnum);
        [x,y] = pol2cart(theta,butterfly_r(theta));
        Xb = [x(:)+0.5 y(:)+0.5];
        Xb = Xb(1:end-1,:);
        [Xb,~] = polarsort(Xb,1);

    end
    domain.Nb = size(Xb,1);
    domain.Xb = Xb;

end

function results = solve_with_schwarz(config,iter)
    

    domain = setup_domain(config.domain,config.test.nnums,iter.innum,iter.shape);
    config.rbf_set.poly = iter.poly;

    %Calculate boundary conditions
    if strcmp(config.PDE.str_bdry,'Dirichlet')
        bool_XbD = true(domain.Nb,1);
        bool_XbN = false(domain.Nb,1);
        
        gD = config.PDE.usol(domain.Xb(:,1),domain.Xb(:,2));
        nNormals = [NaN,NaN];
        gN = [];
    elseif strcmp(config.PDE.str_bdry,'Neumann')
        bool_XbD = false(domain.Nb,1);
        bool_XbN = true(domain.Nb,1);
    
        gD = [];
        nNormals = normals(domain.Xb(:,1),domain.Xb(:,2));
        gN = dot(config.PDE.gbdry_grad(domain.Xb(:,1),domain.Xb(:,2)),nNormals,2);
    elseif strcmp(config.PDE.str_bdry,'Mixed')
        %TODO: move the control for this condition to
        %the top.
        bool_XbD = domain.Xb(:,2)>=domain.Ly/2;
        bool_XbN = domain.Xb(:,2)<domain.Ly/2;
    
        gD = config.PDE.usol(domain.Xb(bool_XbD,1),domain.Xb(bool_XbD,2));
        nNormals = normals(domain.Xb(bool_XbN,1),domain.Xb(bool_XbN,2));
        gN = dot(config.PDE.gbdry_grad(domain.Xb(bool_XbN,1),domain.Xb(bool_XbN,2)),nNormals,2);
    end
    
    
    if config.bool_plot
        figure
        plot(domain.Xbkgd(:,1),domain.Xbkgd(:,2),'.k')
        hold on,axis equal
        plot(domain.Xb(:,1),domain.Xb(:,2),'ro')
        drawnow
        if strcmp(config.PDE.str_bdry,'Neumann')
            quiver(domain.Xb(:,1),domain.Xb(:,2),nNormals(:,1),nNormals(:,2))
        end
    end
    
    % -------------------------------------------------------------
    %
    %
    %%% Build Multilevel Operators on Background Nodes
    
    % Multilevel pre-computation (operators, identifiers and node sets)
    [Llvls_,I_,Rlvls_,ID_,Xlvls] = mlpre(domain.Xbkgd,domain.Xb,domain.nnum,config.bool_plot,config.useGPU);
    Nlvls = size(Xlvls,2);
    % Xbkgd = Xlvls{1}; %TODO: Turn this into a unitTest
    
    % -------------------------------------------------------------
    %
    %
    % ---------
    % ------------
    % ---------------
    % ------------------
    % ---------------------
    % ------------------------
    %%%% for t = 0:dt:1 % I think this is where time dep stuff would go
    
    
    %%% Update Domain ---------------------------------------------
    
    % Update Boundary
    % Xb 
    
    % Detemine which nodes are IN the boundary
    %TODO: make Llvls.A into the sparse square matrix it indicates
    [Llvls,I,Rlvls,ID] = mlin(Xlvls,domain.Xb,Llvls_,I_,Rlvls_,ID_); %TODO: Fix variables names
    
    % Node Sets and Sizes
    Xin = domain.Xbkgd(ID.in{1},:);
    Nin = size(Xin,1);
    Xo = [Xin;domain.Xb];
    No = size(Xo,1);
    
    % Plot 
    if config.bool_plot
        figure
        plot(Xin(:,1),Xin(:,2),'.k')
        hold on,axis equal
        plot(Xlvls{1}(~ID.in{1},1),Xlvls{1}(~ID.in{1},2),'.',"Color",[0.6,0.6,0.6])
        plot(domain.Xb(:,1),domain.Xb(:,2),'*r',"MarkerSize",6,"LineWidth",0.9)
        drawnow
        ax = gca;
        ax.Visible = false;
    
        if config.bool_save
            ax = gca();
            filename = "results/Figures/shape"+num2str(ishape)+"_unfit_nnum"+num2str(iter.nnum)+".eps";
            exportgraphics(ax,config.filePath+filename,'BackgroundColor','none')
            % close
        end

        figure
        for i = 1:size(Xlvls,2)
            if size(Xlvls{i},2) == 2
                plot3(Xlvls{i}(:,1),Xlvls{i}(:,2),Xlvls{i}(:,1)*0+i,'.')
                axis equal
                hold on
                plot3(domain.Xb(:,1),domain.Xb(:,2),domain.Xb(:,1)*0+i,'o')
                plot3(Xlvls{i}(ID.in{i},1),Xlvls{i}(ID.in{i},2),Xlvls{i}(ID.in{i},1)*0+i,'s')
                xlabel('x')
                ylabel('y')
                zlabel('level')
                drawnow
            elseif size(Xlvls{i},2) == 3
                nexttile
                plot3(Xlvls{i}(:,1),Xlvls{i}(:,2),Xlvls{i}(:,3),'.')
                axis equal
                hold on
                plot3(domain.Xb(:,1),domain.Xb(:,2),domain.Xb(:,3),'o')
                plot3(Xlvls{i}(ID.in{i},1),Xlvls{i}(ID.in{i},2),Xlvls{i}(ID.in{i},3),'s')
                xlabel('x')
                ylabel('y')
                zlabel('level')
                drawnow
            end
        end
    end

    
    
    % -------------------------------------------------------------
    %
    %
    %
    %
    %%% Update RHS vector -----------------------------------------
    
    f = config.PDE.frhs(Xin(:,1),Xin(:,2));
    F = [f;
         gD;
         gN];
    
    % -------------------------------------------------------------
    %
    %
    %
    %%% Calculate exact soln --------------------------------------
    
    [DIN,BD,BN] = rbffd_operators(Xin,domain.Xb,config.rbf_set,config.PDE.str_bdry,config.useGPU,bool_XbD,bool_XbN);

    LIN = sparse(DIN.id1,DIN.id2,reshape(DIN.L',1,[])',size(DIN.id,1),Nin);
    LBD = sparse(BD.id1,BD.id2,reshape(BD.I',1,[])',size(BD.id,1),Nin);
    Ldx = sparse(BN.id1,BN.id2,reshape((BN.dx.*repmat(nNormals(:,1),1,size(BN.dx,2)))',[],1)',size(BN.id,1),Nin); 
    Ldy = sparse(BN.id1,BN.id2,reshape((BN.dy.*repmat(nNormals(:,2),1,size(BN.dy,2)))',[],1)',size(BN.id,1),Nin);
    LBN = Ldx+Ldy;

    L = [LIN LBD' LBN';
          LBD sparse(sum(bool_XbD),domain.Nb);
          LBN sparse(sum(bool_XbN),domain.Nb)];
    clear LIN
    pd = symrcm(L);

    % Direct solution
    ud(pd) = L(pd,pd)\F(pd);
    ud = ud';
    results.max_err_ud = max(abs(ud(1:Nin)-config.PDE.usol(Xin(:,1),Xin(:,2))));
    results.max_res_ud = max(abs(F-L*ud));

    if results.max_err_ud>1e-1
        warning("Problem is wrong")
    end
    
    % -------------------------------------------------------------
    %
    %
    %
    %
    %%% Build Near-Boundary Domain and Decompose it ---------------
    
    R = nb_decomp4(iter.layers_nbi,Xin,domain.Xb,config.rbf_set);

    % Plot - near-boundary and core domains
    if config.bool_plot
        figure
        plot(Xin(:,1),Xin(:,2),'.k')
        hold on,axis equal
        plot(domain.Xb(:,1),domain.Xb(:,2),'ro')
        for i=1:size(R,2)
            plot3(Xin(R(:,i),1),Xin(R(:,i),2),Xin(R(:,i),2)*0+i,'s')
        end
        
        figure
        hold on,axis equal
        plot(Xin(R(:,2),1),Xin(R(:,2),2),'xb','MarkerSize',8)
        plot(Xin(R(:,1),1),Xin(R(:,1),2),'+r','MarkerSize',8)
        plot(domain.Xb(:,1),domain.Xb(:,2),'ko')
        legend(["Core Domain, \Omega_1", "Near-boundary Domain, \Omega_2", "Boundary, \Gamma"])
        drawnow
        ax = gca;
        ax.Visible = false;
        
        if config.bool_save
            ax = gca();
            filename = "results/Figures/shape"+num2str(iter.shape)+"_decomp1_nnum"+num2str(iter.nnum)+".eps";
            exportgraphics(ax,config.filePath+filename,'BackgroundColor','none')
            % close
        end
    end
    
    % -------------------------------------------------------------
    %
    %
    %
    %
    %%% Update Boundary Operators  --------------------------------
    
    % Boundary Operators on Interior nodes
    [DIN,BD,BN] = rbffd_operators(Xin,domain.Xb,config.rbf_set,config.PDE.str_bdry,config.useGPU,bool_XbD,bool_XbN);

    DnbL = DIN.L;
    DnbL(~R(:,1),:) = 0;
    DnbL(~R(:,1),1) = 1;
    
    LIN_nb = sparse(DIN.id1,DIN.id2,reshape(DnbL',1,[])',size(DIN.id,1),Nin); 
    LBD = sparse(BD.id1,BD.id2,reshape(BD.I',1,[])',size(BD.id,1),Nin); 
    Ldx = sparse(BN.id1,BN.id2,reshape((BN.dx.*repmat(nNormals(:,1),1,size(BN.dx,2)))',[],1)',size(BN.id,1),Nin); 
    Ldy = sparse(BN.id1,BN.id2,reshape((BN.dy.*repmat(nNormals(:,2),1,size(BN.dy,2)))',[],1)',size(BN.id,1),Nin);
    LBN = Ldx+Ldy;
    
    Lnb = [LIN_nb LBD' LBN';
          LBD sparse(sum(bool_XbD),domain.Nb);
          LBN sparse(sum(bool_XbN),domain.Nb)];
    pnb = symrcm(Lnb);
    
    % -------------------------------------------------------------
    %
    %
    %
    %
    %%% Update Core Domain Operators  --------------------------------
    % Setup dirichlet conditions on nodes outside core domain

    DIN.L(~R(:,2),:) = 0;
    DIN.L(~R(:,2),1) = 1;
    LIN_c = sparse(DIN.id1,DIN.id2,reshape(DIN.L',1,[])',size(DIN.id,1),Nin); 
    
    R_tmp = R(:,2);
    for i=1:Nlvls
        
        Llvls{i}.A(~R_tmp,:) = 0;
        Llvls{i}.A(~R_tmp,1) = 1;
        
        if i < Nlvls
            R_tmp = R_tmp(Rlvls{i}.id);
        end
    end

    % ------------------------------------------------------------
    
    %% Run solver
    
    iter_max = config.solver.iter_max;
    
    %%% Initialize
    
    if config.bool_plot
        fig_sol = figure;
        fig_err = figure;
        fig_res = figure;
    end
    if config.bool_plot2
        fig_relres_conv = figure;
        fig_chg_conv = figure;
        fig_err_conv = figure;
    end
    
    bool_converging = true;
    bool_conv_failed = false;
    tic
    
    while bool_converging
    
        %%% Initialize
        u = zeros(No,1);
        clear max_err 
        clear max_res
        max_err = zeros(iter_max,1);
        max_chg = zeros(iter_max,1);
        rel_res = zeros(iter_max,1);
        std_res = zeros(iter_max,1);
    
        for jj=1:iter_max
    
            uold = u;
    
            %%% Near-Boundary Solves ---------------------------------
            for ii = 1:1
                
                ua = u;
                
                % Direct Solve
                
                f_aug = F(:); 
                f_aug(~R(:,1)) = ua(~R(:,1));
                r = f_aug - Lnb*ua;
                e(pnb) = Lnb(pnb,pnb)\r(pnb);
                if size(e,1) == 1
                    e = e';
                end
                
                if any(isnan(e))
                    warning("you nan'ed out")
                    msgStr = "Shape = %g \n";
                    msgStr = msgStr + "poly = %g \n";
                    msgStr = msgStr + "nnum = %g \n";
                    msgStr = msgStr + "Np = %g \n";
                    msgStr = msgStr + "layers_nbs = %g \n";
                    msgStr = msgStr + "layers_nbi = %g \n";
                    warning(msgStr,iter.shape,iter.poly,iter.nnum,iter.Np,iter.layers_nbs,iter.layers_nbi)
                    bool_converging = false;
                    break
                end

                ua(R(:,1),1) = ua(R(:,1),1) + e(R(:,1));
                ua((Nin+1):end,1) = ua((Nin+1):end,1) + e((Nin+1):end);
                
                if config.bool_plot
                    % Plot Near-Boundary Approximation
                    figure(fig_sol);
                    scatter3(Xin(:,1),Xin(:,2),ua(1:Nin,1),10,ua(1:Nin,1)); clim([-0.31,1.655]); colormap(gca,turbo); xlim([0,1]); ylim([0,1]); zlim([-0.5,2]); view(-37.5,30)
                    axis off
                end

                u = ua;

            end

            % plot new solution
            if config.bool_plot
                figure(fig_sol);
                scatter3(Xin(:,1),Xin(:,2),u(1:Nin,1),[],u(1:Nin,1),'filled')
                zlabel("u(x,y)")
                drawnow
                pause(0.1)
            end
            % --------------------------------------------------------
            
            %%% Interior Multilevel Solve ----------------------------
            ua = u;
            for j = 1:1
                imax = 1;
                f_aug = F(:);
                f_aug(~R(:,2)) = ua(~R(:,2));
                r = f_aug(1:Nin) - LIN_c(1:Nin,:)*ua(1:Nin);
                [emlvl,~,~,~] = mlsolver(r*0,r,Llvls,I,Rlvls,ID,2,2,config.solver.tol_mlvl,imax);
                if any(isnan(emlvl))
                    warning("you nan'ed out")
                    msgStr = "Shape = %g \n";
                    msgStr = msgStr + "poly = %g \n";
                    msgStr = msgStr + "nnum = %g \n";
                    msgStr = msgStr + "layers_nbi = %g \n";
                    warning(msgStr,iter.shape,iter.poly,iter.nnum,iter.layers_nbi)
                    bool_converging = false;
                end
                ua(1:Nin) = ua(1:Nin) + emlvl;
            end
            u(R(:,2)) = ua(R(:,2));
            % --------------------------------------------------------
            

            %%% Residual and Error -----------------------------------
            res = abs(F-L*u); 
            rel_res(jj) = max(abs(res(1:Nin)))/max(abs(f));
            std_res(jj) = std(res);

            err_abs = abs(u(1:Nin)-config.PDE.usol(Xin(:,1),Xin(:,2)));
            max_err(jj) = max(err_abs);

            max_chg(jj) = max(abs(uold(1:Nin)-u(1:Nin)))/max(abs(u(1:Nin)));
            % --------------------------------------------------------

            
            %%% Plots ------------------------------------------------
            if config.bool_plot

                % plot new solution
                figure(fig_sol);
                scatter3(Xin(:,1),Xin(:,2),u(1:Nin,1),[],u(1:Nin,1),'filled')
                zlabel("u(x,y)")
                drawnow
                pause(0.1)

                % plot new error
                figure(fig_err);
                scatter3(Xin(:,1),Xin(:,2),err_abs,[],err_abs,'filled')
                zlabel("Absolute Error")
                title("Error")
                drawnow
                pause(0.1)
                
                % plot new residual
                figure(fig_res);
                scatter3(Xin(:,1),Xin(:,2),res(1:Nin),[],res(1:Nin),'filled')
                zlabel("Error")
                title("Residual Error")
                drawnow
                pause(0.1)
            end

            if config.bool_plot2
                % Plot Convergence of Error
                figure(fig_err_conv)
                semilogy(1:jj,max_err(1:jj),'-or'), hold on
                semilogy(1:jj,results.max_err_ud.*ones(jj,1),'--k')
                drawnow
                xlabel('Iterations')
                ylabel('Maximum absolute error')

                % Plot Convergence of solution
                figure(fig_chg_conv)
                semilogy(1:jj,max_chg(1:jj),'-or')
                drawnow
                xlabel('Iterations')
                ylabel('Maximum absolute relative change')

                % Plot Relative residual
                figure(fig_relres_conv)
                semilogy(1:jj,rel_res(1:jj),'-or'), hold on
                semilogy(1:jj,results.max_res_ud./max(abs(f)).*ones(jj,1),'--k')
                drawnow
                xlabel('Iterations')
                ylabel('Relative residual')

                % % Plot Standard Deviation of residual
                % figure(fig_stdres_conv)
                % semilogy(1:jj,std_res,'-or'), hold on
                % semilogy(1:jj,std(abs(F-L*ud)).*ones(jj,1),'--k')
                % drawnow
                % xlabel('Iterations')
                % ylabel('Standard deviation of residual')
            end

            % --------------------------------------------------------


            %%% Convergence Criteria
            if jj>20
                
                % If the relative residual is smaller than some
                % predefined tolerance, then terminate
                if rel_res(jj)<config.solver.tol_res
                    bool_converging = false;
                    bool_conv_failed = false;
                    break
                end

                slope_std_res = (mean(diff(log(std_res(6:jj-6)))));

                % Standard Dev of residual is shrinking (good)
                if slope_std_res<-9e-2
                    
                    %If the convergence was strong and has significantly
                    %plateaued, relative to convergence rate -- terminate
                    if abs(mean(diff(log(std_res(jj-6:jj))))/slope_std_res)<5e-2
                        bool_converging = false;
                        bool_conv_failed = false;
                        break
                    end

                % Standard Dev of residual is growing (bad)
                elseif slope_std_res>1e-1
                    bool_converging = false;
                    bool_conv_failed = true;
                    break

                % std of resid is stagnant (bad)
                else
                    bool_converging = false;
                    bool_conv_failed = true;
                    break

                end

            end

            if (~bool_converging)|(jj==iter_max)
                break
            end
        end
        if (~bool_converging)|(jj==iter_max)
            break
        end
    end
    if jj==iter_max
        bool_conv_failed = true;
    end
    
    results.elapsedTimes = toc;
    results.errs_conv = max_err(jj);
    results.ress_conv = rel_res(jj);
    results.iters = jj;
    results.conv_failed = bool_conv_failed;
    
    if config.bool_plot
        close(fig_sol) 
        close(fig_err)
        close(fig_res)
    end
    results.Nins = Nin;
end


function handle_results(config, results)

    % Handle results (e.g., plotting or saving)
    if config.bool_plot_results

        for ilayers_nbi = 1:length(config.test.layers_nbis)
            for ishape = 1:length(config.test.shapes)
                for ipoly = 1:length(config.test.polys)
                    
                    % Build file suffix to ID test params
                    filesuffix = "_nbi"+num2str(config.test.layers_nbis(ilayers_nbi))+...
                                 "_poly"+num2str(config.test.polys(ipoly))+...
                                 "_shape"+num2str(config.test.shapes(ishape))+...
                                 "_"+config.PDE.str_bdry(1);

                    % Change results from an array of structures 
                    % into a structure of arrays
                    resultsAoS = results(ilayers_nbi,ishape,ipoly,:);
                    f = fields(resultsAoS(1));
                    for i=1:length(f)
                        resultsSoA.(f{i}) = [resultsAoS.(f{i})];
                    end

                    % Plot
                    plot_results(config, resultsSoA, config.test.polys(ipoly),filesuffix,resultsSoA.Nins)
                    
                    % Save
                    if config.bool_save_results
                        save_results(config.filePath, filesuffix, resultsSoA);
                    end
                end
            end
        end
    end
end

function plot_results(config,results,poly,filesuffix,Nins)

    bool_iters_maxed = (results.iters==config.solver.iter_max);
    bool_conv_failed = results.conv_failed;

    % Plot Overall Residual Convergence
    if config.bool_fig_vis
        figure;
    else
        figure('visible','off');
    end
    loglog(config.test.hs,results.max_res_ud,'*-g','DisplayName','Direct'), hold on
    pp = loglog(config.test.hs,results.ress_conv,'-b');
    hold on
    pp.Annotation.LegendInformation.IconDisplayStyle = 'off';
    %converged
    loglog(config.test.hs(~bool_iters_maxed&~bool_conv_failed),results.ress_conv(~bool_iters_maxed&~bool_conv_failed),'ob','DisplayName',"SLaM, conv"), hold on
    %convergence failed, terminated early
    loglog(config.test.hs(~bool_iters_maxed&bool_conv_failed),results.ress_conv(~bool_iters_maxed&bool_conv_failed),'xr','DisplayName',"SLaM, conv fail")
    %convergence failed, max iterations reached
    loglog(config.test.hs(bool_iters_maxed),results.ress_conv(bool_iters_maxed),'sr','DisplayName',"SLaM, max iters")
    h_ref = poly; %TODO:
    ref_val = results.ress_conv(~bool_iters_maxed&~bool_conv_failed); 
    if isempty(ref_val)
        ref_val = results.max_res_ud(1);
    else
        ref_val = ref_val(1);
    end
    loglog(config.test.hs,config.test.hs.^(h_ref)*10^(round(log(ref_val)/log(10)-log(config.test.hs(1).^(h_ref))/log(10))),'--k','DisplayName',sprintf("h^{%g}",poly))
    xlabel('Mean node distance')
    ylabel('Max Abs Residual')
    set(gca,'xdir','reverse')%,'xscale','log','zscale','log')
    legend("Location","best")
    % title(sprintf("P=%g, Nsd=%g, dsd=%g, dnbc=%g, shape=%g",rbf_set.poly, Np,layers_nbs,layers_nbi,shape))
    if config.bool_save_plot_results
        ax = gca();
        filename = "Figures/residual/SLaM_residual";
        if config.bool_eps
            exportgraphics(ax,config.filePath+filename+filesuffix+".eps",'BackgroundColor','none')
        end
        exportgraphics(ax,config.filePath+filename+filesuffix+".pdf",'BackgroundColor','none')
        if ~config.bool_fig_vis || config.bool_fig_close
            close
        end
    end

    % Plot Overall Error Convergence
    if config.bool_fig_vis
        figure;
    else
        figure('visible','off');
    end
    loglog(config.test.hs,results.max_err_ud,'*-g','DisplayName','Direct'), hold on
    pp = loglog(config.test.hs,results.errs_conv,'-b');
    hold on
    pp.Annotation.LegendInformation.IconDisplayStyle = 'off';
    %converged
    loglog(config.test.hs(~bool_iters_maxed&~bool_conv_failed),results.errs_conv(~bool_iters_maxed&~bool_conv_failed),'ob','DisplayName',"SLaM, conv"), hold on
    %convergence failed, terminated early
    loglog(config.test.hs(~bool_iters_maxed&bool_conv_failed),results.errs_conv(~bool_iters_maxed&bool_conv_failed),'xr','DisplayName',"SLaM, conv fail")
    %convergence failed, max iterations reached
    loglog(config.test.hs(bool_iters_maxed),results.errs_conv(bool_iters_maxed),'sr','DisplayName',"SLaM, max iters")
    h_ref = poly;
    ref_val = results.errs_conv(~bool_iters_maxed&~bool_conv_failed); 
    if isempty(ref_val)
        ref_val = results.max_err_ud(1);
    else
        ref_val = ref_val(1);
    end
    refs_err = config.test.hs.^(h_ref)*10^(round(log(ref_val)/log(10)-log(config.test.hs(1).^(h_ref))/log(10)));
    refs_err(refs_err<1e-15) = 0;
    loglog(config.test.hs,refs_err,'--k','DisplayName',sprintf("h^{%g}",poly))
    xlabel('Mean node distance')
    ylabel('Max Abs Error')
    set(gca,'xdir','reverse')%,'xscale','log','zscale','log')
    % ylim([max(10^(-(2*rbf_set.poly+3)),10^(-15)), 10^(-(rbf_set.poly+1))])
    % axis square
    legend("Location","best")
    % title(sprintf("P=%g, Nsd=%g, dsd=%g, dnbc=%g, shape=%g",rbf_set.poly, Np,layers_nbs,layers_nbi,shape))
    
    if config.bool_save_plot_results
        ax = gca();
        filename = "Figures/error/SLaM_error";
        if config.bool_eps
            exportgraphics(ax,config.filePath+filename+filesuffix+".eps",'BackgroundColor','none')
        end
        exportgraphics(ax,config.filePath+filename+filesuffix+".pdf",'BackgroundColor','none')
        if ~config.bool_fig_vis || config.bool_fig_close
            close
        end
    end
    
    % Plot Elapsed Time
    if config.bool_fig_vis
        figure;
    else
        figure('visible','off');
    end
    pp = loglog(Nins,results.elapsedTimes,'-b');
    hold on
    pp.Annotation.LegendInformation.IconDisplayStyle = 'off';
    %converged
    loglog(Nins(~bool_iters_maxed&~bool_conv_failed),results.elapsedTimes(~bool_iters_maxed&~bool_conv_failed),'ob','DisplayName',"SLaM, conv"), hold on
    %convergence failed, terminated early
    loglog(Nins(~bool_iters_maxed&bool_conv_failed),results.elapsedTimes(~bool_iters_maxed&bool_conv_failed),'xr','DisplayName',"SLaM, conv fail")
    %convergence failed, max iterations reached
    loglog(Nins(bool_iters_maxed),results.elapsedTimes(bool_iters_maxed),'sr','DisplayName',"SLaM, max iters")
    h_ref = 1;
    ref_val = results.elapsedTimes(~bool_iters_maxed&~bool_conv_failed); 
    if isempty(ref_val)
        ref_val = results.elapsedTimes(1);
    else
        ref_val = ref_val(1);
    end
    loglog(Nins,Nins.^(h_ref)*10^(round(log(ref_val)/log(10)-log(Nins(1).^(h_ref))/log(10),1)),'--k','DisplayName','N')
    xlabel('Number of nodes')
    ylabel('Elapsed Time (s)')
    % set(gca,'xdir','reverse')%,'xscale','log','zscale','log')
    % ylim([max(10^(-(2*rbf_set.poly+3)),10^(-15)), 10^(-(rbf_set.poly+1))])
    % axis square
    legend("Location","best")
    % title(sprintf("P=%g, Nsd=%g, dsd=%g, dnbc=%g, shape=%g",rbf_set.poly, Np,layers_nbs,layers_nbi,shape))

    if config.bool_save_plot_results
        ax = gca();
        filename = "Figures/time/SLaM_time";
        if config.bool_eps
            exportgraphics(ax,config.filePath+filename+filesuffix+".eps",'BackgroundColor','none')
        end
        exportgraphics(ax,config.filePath+filename+filesuffix+".pdf",'BackgroundColor','none')
        if ~config.bool_fig_vis || config.bool_fig_close
            close
        end
    end

    % Plot Number of Iterations
    if config.bool_fig_vis
        figure;
    else
        figure('visible','off');
    end
    bar(log(Nins),results.iters), hold on
    xlabel('log(Number of nodes)')
    ylabel('Number of Iterations to Converge')
    % set(gca,'xdir','reverse')%,'xscale','log','zscale','log')
    % title(sprintf("P=%g, Nsd=%g, dsd=%g, dnbc=%g, shape=%g",rbf_set.poly, Np,layers_nbs,layers_nbi,shape))

    if config.bool_save_plot_results
        ax = gca();
        filename = "Figures/iters/SLaM_iters";
        if config.bool_eps
            exportgraphics(ax,config.filePath+filename+filesuffix+".eps",'BackgroundColor','none')
        end
        exportgraphics(ax,config.filePath+filename+filesuffix+".pdf",'BackgroundColor','none')
        if ~config.bool_fig_vis || config.bool_fig_close
            close
        end
    end

end

function save_results(filePath, filesuffix, results)
    
    filename = "mats/results";
    save(filePath+filename+filesuffix+".mat", 'results');
end

function unitTest_configNeumann(config)
    if strcmp(config.PDE.str_bdry,'Neumann')
        if ~isfield(config.PDE,'gbdry_grad')
            msgStr = "Under a Neumann boundary condition";
            msgStr = msgStr + "the gradient along the boundary";
            msgStr = msgStr + "must be specified.\n";
            error(msgStr)
        end
    end
end