function [DIN,BD,BN] = rbffd_operators(Xin,Xb,rbf_set,str_bdry,useGPU,bool_XbD,bool_XbN)

    if useGPU == 1
        rbf_set.op = "D";
        DIN = rbffd_gpu_weights(Xin,Xin,rbf_set);
        %Setup stencils for various conditions on boundary nodes 
        if strcmp(str_bdry,'Dirichlet')
            rbf_set.op = "I";
            BD = rbffd_gpu_weights(Xin,Xb,rbf_set);
            BN = table2struct(cell2table(cell(1,8), 'VariableNames', fieldnames(BD)));
        elseif strcmp(str_bdry,'Neumann')
            rbf_set.op = "D";
            BN = rbffd_gpu_weights(Xin,Xb,rbf_set);
            BD = table2struct(cell2table(cell(1,8), 'VariableNames', fieldnames(BN)));
        elseif strcmp(str_bdry,'Mixed')
            rbf_set.op = "I";
            BD = rbffd_gpu_weights(Xin,Xb(bool_XbD),rbf_set);
            rbf_set.op = "D";
            BN = rbffd_gpu_weights(Xin,Xb(bool_XbN),rbf_set);
        end
    else
        rbf_set.op = "D";
        DIN = rbffd_cpu_weights(Xin,Xin,rbf_set);
        %%Setup stencils for various conditions on boundary nodes 
        if strcmp(str_bdry,'Dirichlet')
            rbf_set.op = "I";
            BD = rbffd_cpu_weights(Xin,Xb,rbf_set);
            BN = table2struct(cell2table(cell(1,8), 'VariableNames', fieldnames(BD)));
        elseif strcmp(str_bdry,'Neumann')
            rbf_set.op = "D";
            BN = rbffd_cpu_weights(Xin,Xb,rbf_set);
            BD = table2struct(cell2table(cell(1,8), 'VariableNames', fieldnames(BN)));
        elseif strcmp(str_bdry,'Mixed')
            rbf_set.op = "I";
            BD = rbffd_cpu_weights(Xin,Xb(bool_XbD),rbf_set);
            rbf_set.op = "D";
            BN = rbffd_cpu_weights(Xin,Xb(bool_XbN),rbf_set);
        end
    end
end