/*
 * BattleAIModelSelection.cpp, part of VCMI engine
 *
 * Authors: listed in file AUTHORS in main folder
 *
 * License: GNU General Public License v2.0 or later
 * Full text of license available in license.txt file, in main folder
 *
 */
#include "StdInc.h"
#include "BattleAIModelSelection.h"

#include "../CConfigHandler.h"


namespace BattleAIModelSelection
{
namespace
{
	std::mutex mutex;
	bool initialized = false;
	std::string current;

	void initUnlocked()
	{
		if(initialized)
			return;
		initialized = true;
		const auto & node = settings["ai"]["mmaiModel"];
		if(node.isString())
			current = node.String();
	}
}

std::string get()
{
	std::lock_guard<std::mutex> lock(mutex);
	initUnlocked();
	return current;
}

void set(const std::string & model)
{
	{
		std::lock_guard<std::mutex> lock(mutex);
		initUnlocked();
		if(current == model)
			return;
		current = model;
	}
	Settings s = settings.write["ai"]["mmaiModel"];
	s->String() = model;
}

bool isScripted(const std::string & model)
{
	return model == "BattleAI" || model == "StupidAI" || model == "VIPBot" || model == "HARBot";
}
}

