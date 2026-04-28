#include "../include/gto/cfr_trainer.h"
#include "../include/gto/leduc_trainer.h"
#include "../include/gto/preflop_config.h"
#include "../include/gto/v2/preflop_v2.h"
#include "../include/gto/v3/solver.h"
#include "../include/gto/v4/solver.h"

#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
bool LooksLikeCsvPath(const std::string& value) {
    if (value.size() < 4) {
        return false;
    }
    const std::string suffix = value.substr(value.size() - 4);
    return suffix == ".csv" || suffix == ".CSV";
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "v4";
    if (mode == "v3") {
        gto::v3::V3Config config;
        config.hero_position = (argc >= 3) ? argv[2] : gto::v3::constants::kDefaultHeroPosition;
        const std::string html_path = (argc >= 4) ? argv[3] : gto::v3::constants::kDefaultHtmlOutput;
        bool write_csv = false;
        std::string csv_path;
        if (argc >= 5) {
            const std::string arg4 = argv[4];
            if (LooksLikeCsvPath(arg4)) {
                write_csv = true;
                csv_path = arg4;
            } else {
                config.hero_test_hand_label = arg4;
            }
        }
        if (argc >= 6) {
            config.hero_test_hand_label = argv[5];
        }
        try {
            gto::v3::RunPreflopV3(config, html_path, csv_path, write_csv);
        } catch (const std::exception& ex) {
            std::cerr << ex.what() << "\n";
            return 1;
        }
        std::cout << "mode=v3\n";
        std::cout << "html_output=" << html_path << "\n";
        if (write_csv) {
            std::cout << "csv_header=" << gto::BuildPreflopCsvHeader() << "\n";
            std::cout << "csv_output=" << csv_path << "\n";
        }
        return 0;
    }

    if (mode == "v4") {
        gto::v4::V4Config config;
        config.hero_position = (argc >= 3) ? argv[2] : gto::v4::constants::kDefaultHeroPosition;
        const std::string html_path = (argc >= 4) ? argv[3] : gto::v4::constants::kDefaultHtmlOutput;
        bool write_csv = false;
        std::string csv_path;
        if (argc >= 5) {
            const std::string arg4 = argv[4];
            if (LooksLikeCsvPath(arg4)) {
                write_csv = true;
                csv_path = arg4;
            } else {
                config.hero_test_hand_label = arg4;
            }
        }
        if (argc >= 6) {
            config.hero_test_hand_label = argv[5];
        }
        if (argc >= 7) {
            config.parallel_threads = std::stoi(argv[6]);
        }
        if (argc >= 8) {
            config.train_sync_batch_loops = std::stoi(argv[7]);
        }
        try {
            gto::v4::RunPreflopV4(config, html_path, csv_path, write_csv);
        } catch (const std::exception& ex) {
            std::cerr << ex.what() << "\n";
            return 1;
        }
        std::cout << "mode=v4\n";
        std::cout << "html_output=" << html_path << "\n";
        if (write_csv) {
            std::cout << "csv_header=" << gto::BuildPreflopCsvHeader() << "\n";
            std::cout << "csv_output=" << csv_path << "\n";
        }
        return 0;
    }

    if (mode == "v2") {
        gto::PreflopSolveConfig config;
        const gto::PreflopComplexityEstimate estimate = gto::EstimatePreflopComplexity(config);
        const std::string html_path = (argc >= 3) ? argv[2] : "preflop_chart_v2.html";
        const bool write_csv = (argc >= 4);
        const std::string csv_path = write_csv ? argv[3] : std::string();
        const std::string position = "CO";
        try {
            gto::v2::RunPreflopV2(config, position, html_path, csv_path, write_csv);
        } catch (const std::exception& ex) {
            std::cerr << ex.what() << "\n";
            return 1;
        }
        std::cout << gto::DescribePreflopConfig(config, estimate);
        std::cout << "mode=v2\n";
        std::cout << "html_output=" << html_path << "\n";
        if (write_csv) {
            std::cout << "csv_header=" << gto::BuildPreflopCsvHeader() << "\n";
            std::cout << "csv_output=" << csv_path << "\n";
        }
        return 0;
    }

    if (mode == "preflop-config") {
        gto::PreflopSolveConfig config;
        const gto::PreflopComplexityEstimate estimate = gto::EstimatePreflopComplexity(config);
        const std::string html_path = (argc >= 3) ? argv[2] : "preflop_chart.html";
        const bool write_csv = (argc >= 4);
        const std::string csv_path = write_csv ? argv[3] : std::string();

        const std::string position = "CO";
        const std::vector<gto::RfiBucketResult> solved = gto::SolveRfiBuckets(config);
        const std::string html = gto::BuildPreflopRfiHeatmapHtml(config, position, solved);

        std::ofstream html_out(html_path, std::ios::trunc);
        if (!html_out.is_open()) {
            std::cerr << "Failed to open html output: " << html_path << "\n";
            return 1;
        }
        html_out << html;
        html_out.close();

        if (write_csv) {
            std::ofstream csv(csv_path, std::ios::trunc);
            if (!csv.is_open()) {
                std::cerr << "Failed to open csv output: " << csv_path << "\n";
                return 1;
            }
            csv << gto::BuildPreflopCsvHeader() << "\n";
            csv << gto::BuildPreflopCsvBootstrapRow(config) << "\n";
            const std::vector<std::string> rfi_rows = gto::GenerateRfiCsvRows(config, position, solved);
            for (const std::string& row : rfi_rows) {
                csv << row << "\n";
            }
            csv.close();
        }

        std::cout << gto::DescribePreflopConfig(config, estimate);
        std::cout << "html_output=" << html_path << "\n";
        std::cout << "rfi_rows=" << solved.size() << "\n";
        if (write_csv) {
            std::cout << "csv_header=" << gto::BuildPreflopCsvHeader() << "\n";
            std::cout << "csv_output=" << csv_path << "\n";
        }
        return 0;
    }

    if (mode == "kuhn") {
        int iterations = 20000;
        if (argc >= 3) {
            iterations = std::stoi(argv[2]);
        }
        gto::CFRPlusTrainer trainer(iterations);
        trainer.train();
        trainer.print_average_strategy();
        std::cout << "\nDone (Kuhn).\n";
        return 0;
    }

    int leduc_iterations = 50000;
    if (argc >= 3) {
        leduc_iterations = std::stoi(argv[2]);
    }
    gto::LeducCFRPlusTrainer trainer(leduc_iterations);
    trainer.train();
    const double exploitability = trainer.compute_exploitability();
    std::cout << "\nLeduc exploitability: " << exploitability << "\n";
    std::cout << "Done (Leduc).\n";
    return 0;
}
