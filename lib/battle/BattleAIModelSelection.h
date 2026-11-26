/*
 * BattleAIModelSelection.h, part of VCMI engine
 *
 * Authors: listed in file AUTHORS in main folder
 *
 * License: GNU General Public License v2.0 or later
 * Full text of license available in license.txt file, in main folder
 *
 */
#pragma once


/// Thread-safe, process-wide choice of the model used by the MMAI battle AI.
/// Written by the GUI (battle window dropdown), read by MMAI (AI thread).
/// Empty string = "use the defaults from MMAI/CONFIG/mmai-settings.json".
/// Otherwise either a scripted bot keyword (BattleAI, StupidAI, VIPBot, HARBot)
/// or an .onnx file name located in MMAI/models/.
/// The initial value is read from settings.json (ai/mmaiModel); changes are kept in memory
/// (ML builds never write settings.json).
namespace BattleAIModelSelection
{
	DLL_LINKAGE std::string get();
	DLL_LINKAGE void set(const std::string & model);
	DLL_LINKAGE bool isScripted(const std::string & model);
}

